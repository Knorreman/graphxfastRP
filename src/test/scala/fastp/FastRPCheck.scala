package fastp

import commoncrawl.CommonCrawlDatasets
import org.apache.spark.graphx.{Edge, Graph, PartitionStrategy}
import org.apache.spark.ml.linalg.{Vectors => MLVectors}
import org.apache.spark.sql.SparkSession

import java.nio.file.{Files, Path}

object FastRPCheck {
  def main(args: Array[String]): Unit = {
    val builder = SparkSession.builder()
      .appName("FastRP check")
      .master("local[2]")
      .config("spark.ui.enabled", "false")
    args.headOption.foreach(builder.config("spark.serializer", _))
    val spark = builder.getOrCreate()
    val sc = spark.sparkContext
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
    val weights = Seq(0.0, 1.0, -0.5, 0.25)
    val r0 = 0.1
    val config = FastRPConfig(dimensions = 2, weights = weights, r0 = r0)

    try {
      // 1. FastRPConfig validation & fluent builder
      val built = FastRPConfig.builder()
        .withDimensions(16)
        .withWeights(0.0, 1.0, 0.5)
        .withSparsity(4)
        .withR0(0.25)
        .withUseVertexFeatures(false)
        .withSeed(42L)
        .withAlgorithm(FastRPAlgorithm.AggregateMessages)
      assert(built.dimensions == 16 && built.weights == Vector(0.0, 1.0, 0.5) && built.sparsity == 4 && built.seed == 42L)
      assertThrowsIllegal(() => FastRPConfig(dimensions = 0))
      assertThrowsIllegal(() => FastRPConfig(sparsity = 0))
      assertThrowsIllegal(() => FastRPConfig(r0 = Double.PositiveInfinity))
      assertThrowsIllegal(() => FastRPConfig(weights = Seq(1.0, Double.NaN)))

      // 2. GraphX API parity & non-mutation
      val graph = Graph(sc.parallelize(vertices.toSeq, 2), sc.parallelize(edges, 2))
        .partitionBy(PartitionStrategy.EdgePartition1D, 2)
      val embeddings = FastRP.embed(graph, config)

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

      import FastRP.FastRPGraphOps
      val viaOps = graph.fastRP(config)
      for (result <- Seq(embeddings, viaOps)) {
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

      // Seed salt determinism & differentiation
      val s1 = FastRP.embedVertices(graph, FastRPConfig(dimensions = 8, weights = Seq(1.0), useVertexFeatures = false, seed = 1L)).collect().toMap
      val s1Repeat = FastRP.embedVertices(graph, FastRPConfig(dimensions = 8, weights = Seq(1.0), useVertexFeatures = false, seed = 1L)).collect().toMap
      val s2 = FastRP.embedVertices(graph, FastRPConfig(dimensions = 8, weights = Seq(1.0), useVertexFeatures = false, seed = 2L)).collect().toMap
      assert(s1.forall { case (id, v) => v.sameElements(s1Repeat(id)) })
      assert(s1.exists { case (id, v) => !v.sameElements(s2(id)) })

      // 3. GraphX queryKnn & standardize
      val labels = sc.parallelize(vertices.keys.toSeq.map(id => (id, s"v$id")), 2)
      val labelRdd = org.apache.spark.graphx.VertexRDD(labels)
      val queryVec = expected(42L)
      val topAll = FastRP.queryKnn(embeddings.vertices, labelRdd, queryVec, k = 3)
      assert(topAll.length == 3 && topAll.head.vertexId == 42L && topAll.head.value == "v42")
      assert(topAll.zip(topAll.tail).forall { case (a, b) => a.distance <= b.distance + 1e-12 })
      val topNoSelf = FastRP.queryKnn(embeddings.vertices, labelRdd, queryVec, k = 2, excludeSelf = Some(42L))
      assert(topNoSelf.length == 2 && topNoSelf.forall(_.vertexId != 42L))
      val topUnlabeled = FastRP.queryKnn(embeddings.vertices, queryVec, k = 2, excludeSelf = Some(42L))
      assert(topUnlabeled.map(_._1).sameElements(topNoSelf.map(_.vertexId)))
      assertThrowsIllegal(() => FastRP.queryKnn(embeddings.vertices, queryVec, k = 0))

      val std = FastRP.standardize(embeddings.vertices).collect().toMap
      assert(std.size == expected.size && std.values.forall(_.forall(java.lang.Double.isFinite)))

      // 4. DataFrame API parity (Array[Double] & ML Vector features, weighted edges, isolated vertices, undirected)
      import spark.implicits._
      val edgesDf = edges.map(e => (e.srcId, e.dstId, e.attr)).toDF("src", "dst", "weight")
      val vertsArrayDf = initial.toSeq.toDF("id", "features")
      val dfResult = FastRPDataFrame.embed(
        edges = edgesDf,
        vertices = Some(vertsArrayDf),
        config = config,
        weightCol = Some("weight"),
        featureCol = Some("features")
      )
      val dfMap = dfResult.collect().map(r => r.getLong(0) -> r.getSeq[Double](1).toArray).toMap
      assert(dfMap.keySet == expected.keySet)
      dfMap.foreach { case (id, vec) =>
        assert(vec.zip(expected(id)).forall { case (x, y) => math.abs(x - y) < 1e-12 }, s"df embedding for $id")
      }

      val vertsMlDf = initial.toSeq.map { case (id, v) => (id, MLVectors.dense(v)) }.toDF("id", "ml_feat")
      val dfMlMap = FastRPDataFrame.embed(
        edges = edgesDf,
        vertices = Some(vertsMlDf),
        config = config,
        weightCol = Some("weight"),
        featureCol = Some("ml_feat")
      ).collect().map(r => r.getLong(0) -> r.getSeq[Double](1).toArray).toMap
      assert(dfMlMap.keySet == expected.keySet)
      dfMlMap.foreach { case (id, vec) =>
        assert(vec.zip(expected(id)).forall { case (x, y) => math.abs(x - y) < 1e-12 }, s"df ml embedding for $id")
      }

      // DataFrame queryKnn & standardize
      val dfStd = FastRPDataFrame.standardize(dfResult)
      assert(dfStd.count() == expected.size)
      val dfWithLabel = dfResult.withColumn("label", org.apache.spark.sql.functions.concat(org.apache.spark.sql.functions.lit("v"), org.apache.spark.sql.functions.col("id")))
      val knnRows = FastRPDataFrame.queryKnn(dfWithLabel, queryVec, k = 2, labelCol = Some("label"), excludeSelf = Some(42L)).collect()
      assert(knnRows.length == 2 && knnRows.forall(_.getLong(0) != 42L))

      // 5. CommonCrawlDatasets.load_graph (directed & undirected)
      val dir = Files.createTempDirectory("fastrp-graph")
      try {
        sc.parallelize(vertices.toSeq, 4).saveAsObjectFile(dir.resolve("vertices").toString)
        sc.parallelize(edges, 4).saveAsObjectFile(dir.resolve("edges").toString)
        val loaded = CommonCrawlDatasets.load_graph[Array[Double], Double](sc, dir.toString, numPartitions = 2)
        val reversed = edges.map(e => Edge(e.dstId, e.srcId, e.attr))
        assert(loaded.edges.getNumPartitions == 2)
        assert(loaded.edges.collect().toSeq.sorted(edgeOrdering) == (edges ++ reversed).sorted(edgeOrdering))
        loaded.vertices.collect().foreach { case (id, vector) =>
          assert(vector.sameElements(initial(id)), s"loaded vertex $id")
        }
        val directed = CommonCrawlDatasets.load_graph[Array[Double], Double](sc, dir.toString, numPartitions = 6, undirected = false)
        assert(directed.edges.getNumPartitions == 6)
        assert(directed.edges.collect().toSeq.sorted(edgeOrdering) == edges.sorted(edgeOrdering))

        // 6. FastRPApp CLI parsing & end-to-end edgelist -> parquet & csv -> tsv
        assert(FastRPApp.parseArgs(Array("--help")).exists(_.showHelp))
        assert(FastRPApp.parseArgs(Array()).isLeft)
        assert(FastRPApp.parseArgs(Array("--edges=a", "--graph-path=b", "--output=c")).isLeft)
        assert(FastRPApp.parseArgs(Array("--edges=a", "--output=c", "--unknown=1")).isLeft)

        val edgeFile = dir.resolve("edges.tsv")
        Files.writeString(edgeFile, "# comment\n1 2 0.5\n2 3 1.0\n3 1 2.0\n")
        val parquetOut = dir.resolve("emb.parquet")
        val parsed = FastRPApp.parseArgs(Array(
          s"--edges=${edgeFile.toString}",
          s"--output=${parquetOut.toString}",
          "--dimensions=4",
          "--weights=0.0,1.0,0.5",
          "--r0=0.1",
          "--undirected=true",
          "--standardize=true",
          "--num-partitions=2",
          "--overwrite"
        )).fold(err => throw new AssertionError(err), identity)
        FastRPApp.run(spark, parsed)
        val readBack = spark.read.parquet(parquetOut.toString)
        assert(readBack.columns.sameElements(Array("id", "embedding")))
        assert(readBack.count() == 3L)

        val tsvOut = dir.resolve("emb.tsv")
        val parsedTsv = parsed.copy(outputPath = Some(tsvOut.toString), outputFormat = "tsv")
        FastRPApp.run(spark, parsedTsv)
        val tsvBack = spark.read.option("header", "true").option("sep", "\t").csv(tsvOut.toString)
        assert(tsvBack.count() == 3L)
      } finally deleteRecursively(dir)
    } finally spark.stop()
  }

  private def assertThrowsIllegal(block: () => Any): Unit = {
    val threw = try { block(); false } catch { case _: IllegalArgumentException => true }
    assert(threw, "Expected IllegalArgumentException")
  }

  private def deleteRecursively(dir: Path): Unit = {
    val paths = Files.walk(dir)
    try paths.sorted(java.util.Comparator.reverseOrder()).forEach(Files.delete(_))
    finally paths.close()
  }

  private val edgeOrdering: Ordering[Edge[Double]] = Ordering.by(e => (e.srcId, e.dstId, e.attr))
}
