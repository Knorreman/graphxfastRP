import fastp.{FastRP, FastRPConfig}
import org.apache.spark.graphx.{Edge, Graph, PartitionStrategy, VertexId, VertexRDD}
import org.apache.spark.mllib.classification.{SVMModel, SVMWithSGD}
import org.apache.spark.mllib.evaluation.{BinaryClassificationMetrics, MulticlassMetrics}
import org.apache.spark.mllib.feature.StandardScaler
import org.apache.spark.mllib.linalg.Vectors
import org.apache.spark.mllib.regression.LabeledPoint
import org.apache.spark.rdd.RDD
import org.apache.spark.storage.StorageLevel
import org.apache.spark.{SparkConf, SparkContext}

object Main {
  def main(args: Array[String]): Unit = {
    println("Hello world!")
    val conf = new SparkConf()
      .setAppName("FastRP")
      .setMaster("local[*]")
      .set("spark.driver.memory", "32g")
      .set("spark.rdd.compress", "true")
      .set("spark.serializer", "org.apache.spark.serializer.KryoSerializer")

    val sc = new SparkContext(conf)
    sc.setLogLevel("WARN")

    val tw_graph = load_twitch_edges(sc)
      .partitionBy(PartitionStrategy.RandomVertexCut)
      .mapEdges(e => e.attr.toDouble)

    tw_graph.vertices.take(10).foreach(println)
    println("num vertices:")
    println(tw_graph.vertices.count())
    println("num edges:")
    println(tw_graph.edges.count())

    val eigenCentrality = tw_graph.staticPageRank(5, 0.0)
    eigenCentrality.vertices
      .sortBy(v => v._2, ascending = false)
      .take(25)
      .foreach(println)

    val tw_features = load_twitch_features(sc)
    tw_features.take(10).foreach(println)

    tw_features.keyBy(t => t.language)
      .mapValues(_ => 1.0)
      .reduceByKey(_ + _)
      .collect()
      .foreach(println)

    println("English or not:")
    tw_features.keyBy(t => t.englishOrNot)
      .mapValues(_ => 1.0)
      .reduceByKey(_ + _)
      .collect()
      .foreach(println)

    val config = FastRPConfig(dimensions = 32, weights = Seq(0.0, 0.0, 1.0, 1.0))
    val twRPGraph = FastRP.embed(tw_graph, config)

    twRPGraph.vertices
      .mapValues(x => x.mkString("Array(", ", ", ")"))
      .take(20)
      .foreach(println)

    classify_twitch_vertices(twRPGraph.vertices, tw_features)
    sc.getPersistentRDDs.foreach { case (_, rdd) => rdd.unpersist(true) }
    sc.stop()
  }

  def load_twitch_edges(sc: SparkContext): Graph[Float, Int] = {
    val path = "D:\\ChromeDownloads\\twitch_gamers\\large_twitch_edges.csv"
    val edges = sc.textFile(path, sc.defaultParallelism)
      .mapPartitionsWithIndex { (idx, iter) => if (idx == 0) iter.drop(1) else iter }
      .map { x =>
        val spl = x.split(",")
        Edge(spl(0).toLong, spl(1).toLong, 1)
      }
    Graph.fromEdges(edges, defaultValue = 1.0f)
  }

  def load_twitch_features(sc: SparkContext): RDD[TwitchFeatures] = {
    val path = "D:\\ChromeDownloads\\twitch_gamers\\large_twitch_features.csv"
    sc.textFile(path)
      .mapPartitionsWithIndex { (idx, iter) => if (idx == 0) iter.drop(1) else iter }
      .map { x =>
        val splits = x.split(",")
        TwitchFeatures(
          views = splits(0).toInt,
          mature = splits(1).toInt,
          numeric_id = splits(5).toLong,
          language = splits(7),
          affiliate = splits(8).toInt
        )
      }
  }

  case class TwitchFeatures(views: Int, mature: Int, numeric_id: Long, language: String, affiliate: Int) {
    def englishOrNot: Int = if (language == "EN") 1 else 0
  }

  def classify_twitch_vertices(vertices: VertexRDD[Array[Double]], twitchFeatures: RDD[TwitchFeatures]): Unit = {
    val idTarget: RDD[(Long, Int)] = twitchFeatures.keyBy(_.numeric_id).mapValues(_.affiliate)
    val data: RDD[(VertexId, LabeledPoint)] = vertices.join(idTarget)
      .mapValues(tpl => LabeledPoint(tpl._2.toFloat, Vectors.dense(tpl._1)))
    classify(data)
  }

  def classify(data: RDD[(VertexId, LabeledPoint)]): Unit = {
    val std = new StandardScaler(withMean = true, withStd = true)
    val scaler = std.fit(data.values.map(_.features))
    val scaledData = data.mapValues(lp => LabeledPoint(lp.label, scaler.transform(lp.features))).cache()

    val svm = new SVMWithSGD()
    svm.optimizer.setNumIterations(400)

    val splits = scaledData.randomSplit(weights = Array(0.7, 0.3), seed = 42L)
    val train = splits(0).persist(StorageLevel.MEMORY_ONLY_SER)
    val test = splits(1).persist(StorageLevel.MEMORY_ONLY_SER)

    val model: SVMModel = svm.run(train.values)
    val predictionAndLabels = test.values.map(lp => (model.predict(lp.features), lp.label)).cache()
    predictionAndLabels.count()

    val metrics = new BinaryClassificationMetrics(predictionAndLabels)
    metrics.precisionByThreshold().collect().foreach { case (t, p) => println(s"Threshold: $t, Precision: $p") }
    metrics.recallByThreshold().collect().foreach { case (t, r) => println(s"Threshold: $t, Recall: $r") }
    metrics.fMeasureByThreshold().collect().foreach { case (t, f) => println(s"Threshold: $t, F-score: $f, Beta = 1") }
    metrics.fMeasureByThreshold(0.5).collect().foreach { case (t, f) => println(s"Threshold: $t, F-score: $f, Beta = 0.5") }

    println(s"Area under precision-recall curve = ${metrics.areaUnderPR()}")
    println(s"Area under ROC = ${metrics.areaUnderROC()}")

    val metrics2 = new MulticlassMetrics(predictionAndLabels)
    println("Confusion matrix:")
    println(metrics2.confusionMatrix)
    println("Summary Statistics")
    println(s"Accuracy = ${metrics2.accuracy}")

    val labels = metrics2.labels
    labels.foreach(l => println(s"Precision($l) = " + metrics2.precision(l)))
    labels.foreach(l => println(s"Recall($l) = " + metrics2.recall(l)))
    labels.foreach(l => println(s"FPR($l) = " + metrics2.falsePositiveRate(l)))
    labels.foreach(l => println(s"F1-Score($l) = " + metrics2.fMeasure(l)))

    println(s"Weighted precision: ${metrics2.weightedPrecision}")
    println(s"Weighted recall: ${metrics2.weightedRecall}")
    println(s"Weighted F1 score: ${metrics2.weightedFMeasure}")
    println(s"Weighted false positive rate: ${metrics2.weightedFalsePositiveRate}")

    predictionAndLabels
      .map { case (rawPred, label) => ((if (rawPred > 0.0) 1.0 else 0.0, label), 1.0) }
      .reduceByKey(_ + _)
      .collect()
      .foreach(println)
  }
}
