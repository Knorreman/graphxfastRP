package fastp

import commoncrawl.CommonCrawlDatasets
import org.apache.spark.{SparkConf, SparkContext}
import org.apache.spark.graphx.{Edge, Graph, PartitionStrategy}

import java.nio.file.Files

object FastRPCheck {
  def main(args: Array[String]): Unit = {
    val conf = new SparkConf()
      .setAppName("FastRP check")
      .setMaster("local[2]")
      .set("spark.ui.enabled", "false")
    args.headOption.foreach(conf.set("spark.serializer", _))
    val sc = new SparkContext(conf)
    sc.setLogLevel("ERROR")

    val vertices = Map(
      -7L -> Array(1.0, 3.0),
      42L -> Array(2.0, 0.0),
      81L -> Array(0.0, 0.0),
      99L -> Array(-2.0, 1.0),
      5000L -> Array(4.0, -3.0)
    )
    val edges = Seq(
      Edge(-7L, 42L, 0.5),
      Edge(-7L, 42L, 0.5),
      Edge(42L, 42L, -2.0),
      Edge(42L, 81L, 1.0),
      Edge(81L, 42L, 0.0),
      Edge(-7L, 99L, 2.0)
    )
    val initial = vertices.map { case (id, vector) => (id, vector.clone()) }
    val weights = Array(0.0, 1.0, -0.5, 0.25)
    val r0 = 0.1
    try {
      val graph = Graph(sc.parallelize(vertices.toSeq, 2), sc.parallelize(edges, 2))
        .partitionBy(PartitionStrategy.EdgePartition1D, 2)
      val embeddings = FastRP.fastRPAM(graph, 2, weights, r0 = r0)

      def weighted(vector: Array[Double], weight: Double): Array[Double] = {
        val norm = math.sqrt(vector.map(x => x * x).sum)
        vector.map(x => if (norm == 0.0) x else x / norm * weight)
      }

      var current = initial
      var expected = initial.view.mapValues(weighted(_, r0)).toMap
      val incoming = edges.groupBy(_.dstId)
      weights.foreach { weight =>
        current = current.map { case (id, vector) =>
          val next = incoming.get(id).fold(vector) { neighbors =>
            vector.indices.map { dim =>
              neighbors.map(e => current(e.srcId)(dim) * e.attr).sum / neighbors.length
            }.toArray
          }
          (id, next)
        }
        expected = expected.map { case (id, sum) =>
          val update = weighted(current(id), weight)
          (id, sum.indices.map(dim => sum(dim) + update(dim)).toArray)
        }
      }

      for (result <- Seq(embeddings, embeddings)) {
        val actual = result.vertices.collect().toMap
        assert(actual.keySet == expected.keySet)
        actual.foreach { case (id, vector) =>
          assert(vector.length == expected(id).length, s"embedding length for $id")
          assert(vector.zip(expected(id)).forall { case (x, y) => math.abs(x - y) < 1e-12 }, s"embedding for $id")
        }
        assert(result.edges.collect().toSeq.sorted(edgeOrdering) == edges.sorted(edgeOrdering))
      }
      graph.vertices.collect().foreach { case (id, vector) =>
        assert(vector.sameElements(initial(id)), s"input changed for $id")
      }
      val dir = Files.createTempDirectory("fastrp-graph")
      val dirPath = dir.toString
      try {
        sc.parallelize(vertices.toSeq, 4).saveAsObjectFile(dir.resolve("vertices").toString)
        sc.parallelize(edges, 4).saveAsObjectFile(dir.resolve("edges").toString)
        val loaded = CommonCrawlDatasets.load_graph[Array[Double], Double](sc, dirPath, numPartitions = 2)
        val reversed = edges.map(e => Edge(e.dstId, e.srcId, e.attr))
        assert(loaded.edges.getNumPartitions == 2)
        assert(loaded.edges.collect().toSeq.sorted(edgeOrdering) == (edges ++ reversed).sorted(edgeOrdering))
        loaded.vertices.collect().foreach { case (id, vector) =>
          assert(vector.sameElements(initial(id)), s"loaded vertex $id")
        }
        val directed = CommonCrawlDatasets.load_graph[Array[Double], Double](sc, dirPath, numPartitions = 6, undirected = false)
        assert(directed.edges.getNumPartitions == 6)
        assert(directed.edges.collect().toSeq.sorted(edgeOrdering) == edges.sorted(edgeOrdering))
      } finally {
        val paths = Files.walk(dir)
        try paths.sorted(java.util.Comparator.reverseOrder()).forEach(Files.delete(_))
        finally paths.close()
      }
    } finally sc.stop()
  }

  private val edgeOrdering: Ordering[Edge[Double]] = Ordering.by(e => (e.srcId, e.dstId, e.attr))
}
