package commoncrawl

import commoncrawl.CommonCrawlDatasets.{CommonCrawlEdges, CommonCrawlVertices, Ranks, save_path10k}
import fastp.FastRP.{FastRPMessage, FastRPVertex, embed, queryKnn, standardize}
import fastp.FastRPConfig
import org.apache.spark.graphx.{Graph, VertexId, VertexRDD}
import org.apache.spark.mllib.evaluation.MulticlassMetrics
import org.apache.spark.mllib.feature.StandardScaler
import org.apache.spark.mllib.linalg.Vectors
import org.apache.spark.mllib.regression.LabeledPoint
import org.apache.spark.mllib.tree.RandomForest
import org.apache.spark.rdd.RDD
import org.apache.spark.storage.StorageLevel
import org.apache.spark.{SparkConf, SparkContext}

object CommonCrawlFastRP {
  def main(args: Array[String]): Unit = {
    val conf = new SparkConf()
      .setAppName("FastRPCommonCrawl")
      .setMaster("local[*]")
      .set("spark.local.dir", "D:\\sparklocal\\")
      .set("spark.driver.memory", "45g")
      .set("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
      .registerKryoClasses(Array(classOf[Ranks], classOf[CommonCrawlVertices], classOf[CommonCrawlEdges], classOf[Array[Double]],
        classOf[FastRPVertex], classOf[FastRPMessage]))

    val sc = new SparkContext(conf)
    sc.setLogLevel("WARN")

    val graph10k: Graph[String, Double] = CommonCrawlDatasets.load_graph[String, Double](sc, save_path10k, numPartitions = 16)

    println("www10k vertices:")
    println(graph10k.vertices.count())
    println("www10k edges:")
    println(graph10k.edges.count())

    val weights: Seq[Double] = Seq(0.0, 0.0, 1.0, 1.0, 0.5, 0.1, 0.025)
    val config = FastRPConfig(dimensions = 256, weights = weights, r0 = 0.0001)
    val fastRP10k: Graph[Array[Double], Double] = embed(graph10k, config)

    val embeddings = fastRP10k.vertices.persist(StorageLevel.MEMORY_AND_DISK)
    val normedVertexVectors = standardize(embeddings).persist(StorageLevel.MEMORY_AND_DISK)

    normedVertexVectors
      .mapValues(x => x.mkString("Array(", ", ", ")"))
      .take(10)
      .foreach(println)

    classify_website(normedVertexVectors, graph10k.vertices)
    embeddings.unpersist()

    val queries = Seq(
      "query" -> "com.nytimes", "query2" -> "com.arsenal", "query3" -> "com.delta",
      "query4" -> "com.latimes", "query5" -> "com.mckinsey", "query6" -> "com.wikihow",
      "query7" -> "com.hardrock", "query8" -> "com.renegadehealth", "query9" -> "com.google",
      "query11" -> "org.python", "query12" -> "com.twitter", "query13" -> "org.4chan",
      "query14" -> "com.apple", "query10" -> "org.scala-lang", "query16" -> "org.apache.spark",
      "query17" -> "org.scikit-learn", "query18" -> "org.tensorflow"
    )
    val sites = queries.iterator.map(_._2).toSet
    val queryVectors = graph10k.vertices
      .filter { case (_, name) => sites(name) }
      .innerJoin(normedVertexVectors) { (_, name, vector) => (name, vector) }
      .values.collectAsMap()

    queries.foreach { case (label, site) =>
      println(label)
      queryVectors.get(site) match {
        case Some(vector) =>
          queryKnn(normedVertexVectors, graph10k.vertices, vector, k = 11).foreach { r =>
            println((r.distance, (r.vertexId, r.value)))
          }
        case None =>
          println(s"Skipping query for missing site: $site")
      }
    }
  }

  def classify_website(embeddings: VertexRDD[Array[Double]], websites: VertexRDD[String]): Unit = {
    val idAndDomain = websites
      .mapValues(web => web.split("\\.")(0))
      .cache()
    val idAndDomainMap = idAndDomain.values
      .distinct()
      .zipWithIndex()
      .collectAsMap()

    val idAndDomainMapBc = websites.sparkContext.broadcast(idAndDomainMap)
    val idAndLabel = idAndDomain.mapValues(domain => idAndDomainMapBc.value(domain))

    val idAndLabeledPoint = embeddings.join(idAndLabel)
      .mapValues(tpl => LabeledPoint(tpl._2.toDouble, Vectors.dense(tpl._1)))
    println("Number of classes: " + idAndDomainMap.size)

    classify(idAndLabeledPoint, idAndDomainMap.size)
  }

  def classify(data: RDD[(VertexId, LabeledPoint)], numClasses: Int): Unit = {
    val std = new StandardScaler(withMean = true, withStd = true)
    val scaler = std.fit(data.values.map(lp => lp.features))
    val scaledData = data.mapValues(lp => LabeledPoint(lp.label, scaler.transform(lp.features))).cache()

    val categoricalFeaturesInfo = Map[Int, Int]()
    val numTrees = 16
    val featureSubsetStrategy = "auto"
    val impurity = "gini"
    val maxDepth = 8
    val maxBins = 32

    val splits = scaledData.randomSplit(weights = Array(0.7, 0.3), seed = 42L)
    val train = splits(0).values.persist(StorageLevel.MEMORY_ONLY_SER)
    val test = splits(1).values.persist(StorageLevel.MEMORY_ONLY_SER)

    val model = RandomForest.trainClassifier(
      train, numClasses, categoricalFeaturesInfo,
      numTrees, featureSubsetStrategy, impurity, maxDepth, maxBins
    )
    val predictionAndLabels = test.map(lp => (model.predict(lp.features), lp.label))
    val metrics = new MulticlassMetrics(predictionAndLabels)

    println("Summary Statistics")
    println(s"Accuracy = ${metrics.accuracy}")
    println(s"Weighted precision: ${metrics.weightedPrecision}")
    println(s"Weighted recall: ${metrics.weightedRecall}")
    println(s"Weighted F1 score: ${metrics.weightedFMeasure}")
    println(s"Weighted false positive rate: ${metrics.weightedFalsePositiveRate}")
  }
}
