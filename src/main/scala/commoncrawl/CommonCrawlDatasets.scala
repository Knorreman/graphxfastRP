package commoncrawl

import org.apache.spark.graphx._
import org.apache.spark.rdd.RDD
import org.apache.spark.storage.StorageLevel
import org.apache.spark.{HashPartitioner, SparkConf, SparkContext}

import java.nio.file.Paths

import scala.reflect.ClassTag

object CommonCrawlDatasets {
  val RANKS_PATH = "H:\\commoncrawl\\ranks.txt"
  val EDGES_PATH = "H:\\commoncrawl\\edges.txt"
  val VERTICES_PATH = "H:\\commoncrawl\\vertices.txt"
  val save_path10k = "D:\\commoncrawl\\www10k\\"
  val save_path200k = "D:\\commoncrawl\\www200k\\"
  val save_path500k = "D:\\commoncrawl\\www500k\\"
  val save_path1m = "D:\\commoncrawl\\www1m\\"
  val save_path5m = "D:\\commoncrawl\\www5m\\"
  def main(args: Array[String]): Unit = {

    val conf = new SparkConf()
      .setAppName("FastRPCommonCrawl")
      .setMaster("local[*]")
      .set("spark.local.dir", "D:\\sparklocal\\")
      .set("spark.driver.memory", "16g")
      .set("spark.rdd.compress", "true")
      .set("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
      .registerKryoClasses(Array(classOf[Ranks], classOf[CommonCrawlVertices], classOf[CommonCrawlEdges]))

    val sc = new SparkContext(conf)
    sc.setLogLevel("WARN")

    val subsets = Seq(
      (10_000L, "10k", save_path10k),
      (200_000L, "200k", save_path200k),
      (500_000L, "500k", save_path500k),
      (1_000_000L, "1m", save_path1m),
      (5_000_000L, "5m", save_path5m)
    )

    subsets.foreach { case (limit, label, savePath) =>
      println(s"Creating $label subset")
      sc.setJobDescription(s"Creating $label subset")
      val ccGraph = create_subset(sc, hc_limit = limit)

      println(s"Num Vertices $label:")
      println(ccGraph.vertices.count())

      println(s"Num edges $label:")
      println(ccGraph.edges.count())

      println(s"Saving WWW-${label.toUpperCase} graph")
      sc.setJobDescription(s"Saving WWW-${label.toUpperCase} graph")
      save_graph(ccGraph, savePath)

      sc.getPersistentRDDs.foreach { case (_, rdd) => rdd.unpersist(true) }
    }

    sc.stop()
  }

  def create_subset(sc: SparkContext, hc_limit: Long): Graph[String, Double] = {

    val ranks = load_ranks(sc, hc_limit)
    val vertices = load_vertices(sc)
    val filtered_vertices = vertices
      .keyBy(ccv => ccv.host)
      .join(ranks.keyBy(r => r.host_rev))

    val filtered_processed_vertices: RDD[(VertexId, String)] = filtered_vertices
      .values
      .map(tpl => (tpl._1.id, tpl._1.host))

    val edges: RDD[CommonCrawlEdges] = load_edges(sc)
    val filtered_edges = edges
      .keyBy(e => e.srcId)
      .join(filtered_processed_vertices)
      .values
      .map(tpl => tpl._1)
      .keyBy(e => e.dstId)
      .join(filtered_processed_vertices)
      .values
      .map(tpl => tpl._1)

    val graph_edges = filtered_edges
      .map(e => Edge(srcId = e.srcId, dstId = e.dstId, attr = 1.0))
      .distinct()

    val ccGraph = Graph(filtered_processed_vertices, graph_edges,
      defaultVertexAttr = null.asInstanceOf[String],
      edgeStorageLevel = StorageLevel.MEMORY_AND_DISK,
      vertexStorageLevel = StorageLevel.MEMORY_AND_DISK)
      .filter(
        graph => {
          val degrees: VertexRDD[Int] = graph.degrees
          graph.outerJoinVertices(degrees) { (vid, data, deg) => deg.getOrElse(0) }
        },
        vpred = (vid: VertexId, deg: Int) => deg > 0
      )
      .partitionBy(PartitionStrategy.EdgePartition2D)

    ccGraph.vertices.take(10)
      .foreach(println)
    ccGraph
  }

  case class Ranks(hc_pos: Long, hc_val: Double, pr_pos: Long, pr_val: Double, host_rev: String)
  case class CommonCrawlVertices(id: Long, host: String)
  case class CommonCrawlEdges(srcId: Long, dstId: Long)

  def load_ranks(sc: SparkContext, hc_rank_limit: Long = 10000): RDD[Ranks] = {
    sc.textFile(RANKS_PATH)
      .mapPartitionsWithIndex { (idx, iter) => if (idx == 0) iter.drop(1) else iter }
      .map(s => {
        val splits = s.split("\t")
        Ranks(hc_pos = splits(0).toLong,
          hc_val = splits(1).toDouble,
          pr_pos = splits(2).toLong,
          pr_val = splits(3).toDouble,
          host_rev = splits(4))
      })
      .filter(sl => sl.hc_pos <= hc_rank_limit )
  }

  def load_edges(sc: SparkContext): RDD[CommonCrawlEdges] = {
    sc.textFile(EDGES_PATH)
      .map(s => {
        val splits = s.split("\t")
        CommonCrawlEdges(srcId = splits(0).toLong, dstId = splits(1).toLong)
      })
  }

  def load_vertices(sc: SparkContext): RDD[CommonCrawlVertices] = {
    sc.textFile(VERTICES_PATH)
      .map(s => {
        val splits = s.split("\t")
        CommonCrawlVertices(id = splits(0).toLong, host = splits(1))
      })
  }

  def save_graph[VD, ED](graph: Graph[VD, ED], path: String): Unit = {
    graph.vertices.saveAsObjectFile(Paths.get(path, "vertices").toString)
    graph.edges.saveAsObjectFile(Paths.get(path, "edges").toString)
  }

  def load_graph[VD: ClassTag, ED: ClassTag](sc: SparkContext, path: String, numPartitions: Int = 128, undirected: Boolean = true): Graph[VD, ED] = {
    val vertices = sc.objectFile[(VertexId, VD)](Paths.get(path, "vertices").toString)
      .coalesce(numPartitions)
      .partitionBy(new HashPartitioner(numPartitions))
    val edgesBase = sc.objectFile[Edge[ED]](Paths.get(path, "edges").toString)
      .coalesce(numPartitions)
    val edges = if (undirected) {
      edgesBase.flatMap(e => Iterator(e, Edge(e.dstId, e.srcId, e.attr)))
    } else edgesBase

    // The saved edge partitions can be read together without reshuffling the graph.
    val partitionedEdges = if (edges.getNumPartitions == numPartitions) edges else edges.repartition(numPartitions)

    Graph(vertices,
        partitionedEdges,
        defaultVertexAttr = null.asInstanceOf[VD],
        edgeStorageLevel = StorageLevel.MEMORY_AND_DISK,
        vertexStorageLevel = StorageLevel.MEMORY_AND_DISK)
  }

}
