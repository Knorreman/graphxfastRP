package fastp

import org.apache.spark.graphx.{Edge, Graph, VertexId}
import org.apache.spark.sql.{DataFrame, SaveMode, SparkSession}
import org.apache.spark.sql.functions.col
import org.apache.spark.sql.types.{ArrayType, DoubleType, LongType, StringType, StructField, StructType}

import java.nio.file.Paths

/**
 * Unified CLI / `spark-submit` entry point for distributed FastRP.
 *
 * Example:
 * {{{
 * spark-submit --class fastp.FastRPApp graphxfastRP.jar \
 *   --edges=data/edges.tsv --format=edgelist --undirected=true \
 *   --dimensions=256 --weights=0.0,0.0,1.0,1.0,0.5 --r0=0.0001 \
 *   --output=data/embeddings --output-format=parquet --overwrite
 * }}}
 */
object FastRPApp {

  final case class CliOptions(
      edgesPath: Option[String] = None,
      graphPath: Option[String] = None,
      verticesPath: Option[String] = None,
      outputPath: Option[String] = None,
      inputFormat: String = "auto",
      outputFormat: String = "parquet",
      delimiter: Option[String] = None,
      header: Option[Boolean] = None,
      srcCol: String = "src",
      dstCol: String = "dst",
      weightCol: Option[String] = None,
      idCol: String = "id",
      featureCol: Option[String] = None,
      outputCol: String = "embedding",
      dimensions: Int = FastRPConfig.DefaultDimensions,
      weights: Seq[Double] = FastRPConfig.DefaultWeights,
      sparsity: Int = FastRPConfig.DefaultSparsity,
      r0: Double = 0.0,
      seed: Long = 0L,
      useVertexFeatures: Boolean = true,
      algorithm: FastRPAlgorithm = FastRPAlgorithm.AggregateMessages,
      undirected: Boolean = false,
      numPartitions: Option[Int] = None,
      checkpointDir: Option[String] = None,
      standardize: Boolean = false,
      overwrite: Boolean = false,
      showHelp: Boolean = false
  ) {
    def toFastRPConfig: FastRPConfig = FastRPConfig(
      dimensions = dimensions,
      weights = weights,
      sparsity = sparsity,
      r0 = r0,
      useVertexFeatures = useVertexFeatures,
      seed = seed,
      algorithm = algorithm
    )
  }

  val usage: String =
    """Usage: fastp.FastRPApp [options]
      |
      |Input / Output:
      |  --edges=<path>               Edge input file or directory (edgelist, csv, parquet, json)
      |  --graph-path=<path>          GraphX objectFile directory containing vertices/ and edges/
      |  --vertices=<path>            Optional vertex input file or directory
      |  --output=<path>              Output path for node embeddings (required unless --help)
      |  --format=<fmt>               Input format: auto | edgelist | csv | parquet | json | graphx (default: auto)
      |  --output-format=<fmt>        Output format: parquet | csv | json | tsv (default: parquet)
      |  --delimiter=<str>            Delimiter for csv/edgelist inputs
      |  --header=<true|false>        Whether csv input has a header row (default: true for csv, false for edgelist)
      |  --src-col=<name>             Source vertex column name (default: src)
      |  --dst-col=<name>             Destination vertex column name (default: dst)
      |  --weight-col=<name>          Optional edge weight column name
      |  --id-col=<name>              Vertex ID column name (default: id)
      |  --feature-col=<name>         Optional initial feature vector column in vertices
      |  --output-col=<name>          Output embedding column name (default: embedding)
      |  --overwrite                  Overwrite output path if it already exists
      |
      |FastRP Parameters:
      |  --dimensions=<int>           Embedding dimensionality (default: 256)
      |  --weights=<w1,w2,...>        Comma-separated hop weights (default: 0.0,0.0,1.0,1.0,0.5,0.1,0.025)
      |  --sparsity=<int>             Sparse projection factor s (default: 3)
      |  --r0=<double>                Hop-0 initial vector weight (default: 0.0)
      |  --seed=<long>                Random seed salt XORed with vertex IDs (default: 0)
      |  --use-vertex-features=<bool> Use Array[Double]/Vector vertex features if present (default: true)
      |  --algorithm=<am|pregel>      Propagation engine (default: am)
      |  --undirected=<true|false>    Symmetrize edges by adding reverse edges (default: false)
      |  --standardize=<true|false>   Zero-mean unit-variance standardize output columns (default: false)
      |
      |Spark:
      |  --num-partitions=<int>       Target partition count
      |  --checkpoint-dir=<path>      Optional Spark checkpoint directory
      |  -h, --help                   Show this help message
      |""".stripMargin

  def parseArgs(args: Array[String]): Either[String, CliOptions] = {
    var opts = CliOptions()
    var i = 0
    try {
      while (i < args.length) {
        val arg = args(i)
        if (arg == "--help" || arg == "-h") {
          return Right(opts.copy(showHelp = true))
        } else if (arg == "--overwrite") {
          opts = opts.copy(overwrite = true)
        } else if (arg.startsWith("--") && arg.contains("=")) {
          val eq = arg.indexOf('=')
          val key = arg.substring(2, eq)
          val value = arg.substring(eq + 1)
          opts = applyOption(opts, key, value)
        } else if (arg.startsWith("--") && i + 1 < args.length) {
          val key = arg.substring(2)
          val value = args(i + 1)
          i += 1
          opts = applyOption(opts, key, value)
        } else {
          return Left(s"Unrecognized or incomplete option: $arg")
        }
        i += 1
      }
      validate(opts).map(_ => opts)
    } catch {
      case e: IllegalArgumentException => Left(e.getMessage)
    }
  }

  private def applyOption(opts: CliOptions, key: String, value: String): CliOptions = key match {
    case "edges"               => opts.copy(edgesPath = Some(value))
    case "graph-path"          => opts.copy(graphPath = Some(value))
    case "vertices"            => opts.copy(verticesPath = Some(value))
    case "output"              => opts.copy(outputPath = Some(value))
    case "format"              => opts.copy(inputFormat = value.trim.toLowerCase)
    case "output-format"       => opts.copy(outputFormat = value.trim.toLowerCase)
    case "delimiter"           => opts.copy(delimiter = Some(value))
    case "header"              => opts.copy(header = Some(parseBool(key, value)))
    case "src-col"             => opts.copy(srcCol = value)
    case "dst-col"             => opts.copy(dstCol = value)
    case "weight-col"          => opts.copy(weightCol = Some(value))
    case "id-col"              => opts.copy(idCol = value)
    case "feature-col"         => opts.copy(featureCol = Some(value))
    case "output-col"          => opts.copy(outputCol = value)
    case "dimensions"          => opts.copy(dimensions = value.toInt)
    case "weights"             => opts.copy(weights = parseWeights(value))
    case "sparsity"            => opts.copy(sparsity = value.toInt)
    case "r0"                  => opts.copy(r0 = value.toDouble)
    case "seed"                => opts.copy(seed = value.toLong)
    case "use-vertex-features" => opts.copy(useVertexFeatures = parseBool(key, value))
    case "algorithm"           => opts.copy(algorithm = FastRPAlgorithm.parse(value))
    case "undirected"          => opts.copy(undirected = parseBool(key, value))
    case "standardize"         => opts.copy(standardize = parseBool(key, value))
    case "num-partitions"      => opts.copy(numPartitions = Some(value.toInt))
    case "checkpoint-dir"      => opts.copy(checkpointDir = Some(value))
    case other                 => throw new IllegalArgumentException(s"Unknown option: --$other")
  }

  private def parseBool(key: String, value: String): Boolean = value.trim.toLowerCase match {
    case "true" | "1" | "yes"  => true
    case "false" | "0" | "no"  => false
    case other => throw new IllegalArgumentException(s"Invalid boolean for --$key: '$other'")
  }

  private def parseWeights(raw: String): Seq[Double] = {
    val parts = raw.split(",").iterator.map(_.trim).filter(_.nonEmpty).map(_.toDouble).toVector
    if (parts.isEmpty) throw new IllegalArgumentException("--weights must contain at least one value")
    parts
  }

  private def validate(opts: CliOptions): Either[String, Unit] = {
    if (opts.edgesPath.isEmpty && opts.graphPath.isEmpty) {
      return Left("Either --edges=<path> or --graph-path=<path> is required")
    }
    if (opts.edgesPath.isDefined && opts.graphPath.isDefined) {
      return Left("Specify only one of --edges or --graph-path")
    }
    if (opts.outputPath.isEmpty) {
      return Left("--output=<path> is required")
    }
    val validIn = Set("auto", "edgelist", "csv", "parquet", "json", "graphx")
    if (!validIn.contains(opts.inputFormat)) {
      return Left(s"Unsupported --format='${opts.inputFormat}' (expected: ${validIn.toSeq.sorted.mkString(", ")})")
    }
    val validOut = Set("parquet", "csv", "json", "tsv")
    if (!validOut.contains(opts.outputFormat)) {
      return Left(s"Unsupported --output-format='${opts.outputFormat}' (expected: ${validOut.toSeq.sorted.mkString(", ")})")
    }
    if (opts.numPartitions.exists(_ <= 0)) {
      return Left(s"--num-partitions must be > 0, got ${opts.numPartitions.get}")
    }
    opts.toFastRPConfig // validates dimensions, sparsity, weights, r0
    Right(())
  }

  def resolveFormat(opts: CliOptions): String = {
    if (opts.graphPath.isDefined) "graphx"
    else if (opts.inputFormat != "auto") opts.inputFormat
    else {
      val path = opts.edgesPath.get.toLowerCase
      if (path.endsWith(".parquet")) "parquet"
      else if (path.endsWith(".json") || path.endsWith(".jsonl")) "json"
      else if (path.endsWith(".csv")) "csv"
      else "edgelist"
    }
  }

  def run(spark: SparkSession, opts: CliOptions): DataFrame = {
    opts.checkpointDir.foreach(spark.sparkContext.setCheckpointDir)
    val config = opts.toFastRPConfig
    val fmt = resolveFormat(opts)

    val rawEmbeddings: DataFrame = if (fmt == "graphx") {
      val path = opts.graphPath.get
      val sc = spark.sparkContext
      val numParts = opts.numPartitions.getOrElse(math.max(1, sc.defaultParallelism))
      val vertices = sc.objectFile[(VertexId, Any)](Paths.get(path, "vertices").toString).coalesce(numParts)
      val edgesBase = sc.objectFile[Edge[Double]](Paths.get(path, "edges").toString).coalesce(numParts)
      val edges = if (opts.undirected) edgesBase.flatMap(e => Iterator(e, Edge(e.dstId, e.srcId, e.attr))) else edgesBase
      val graph = Graph(vertices, if (edges.getNumPartitions == numParts) edges else edges.repartition(numParts), defaultVertexAttr = null.asInstanceOf[Any])
      val verts = FastRP.embedVertices(graph, config)
      import spark.implicits._
      verts.toDF(opts.idCol, opts.outputCol)
    } else {
      val (edgesDf, detectedWeightCol) = loadEdges(spark, opts, fmt)
      val verticesDf = opts.verticesPath.map(loadVertices(spark, _, opts, fmt))
      FastRPDataFrame.embed(
        edges = edgesDf,
        vertices = verticesDf,
        config = config,
        srcCol = opts.srcCol,
        dstCol = opts.dstCol,
        weightCol = opts.weightCol.orElse(detectedWeightCol),
        idCol = opts.idCol,
        featureCol = opts.featureCol,
        outputCol = opts.outputCol,
        undirected = opts.undirected,
        numPartitions = opts.numPartitions
      )
    }

    val result = if (opts.standardize) {
      FastRPDataFrame.standardize(rawEmbeddings, idCol = opts.idCol, embeddingCol = opts.outputCol, outputCol = opts.outputCol)
    } else rawEmbeddings

    writeEmbeddings(result, opts)
    result
  }

  private def loadEdges(spark: SparkSession, opts: CliOptions, fmt: String): (DataFrame, Option[String]) = {
    val path = opts.edgesPath.get
    fmt match {
      case "parquet" => (spark.read.parquet(path), None)
      case "json"    => (spark.read.json(path), None)
      case "csv" =>
        val df = spark.read
          .option("header", opts.header.getOrElse(true).toString)
          .option("sep", opts.delimiter.getOrElse(","))
          .option("inferSchema", "true")
          .csv(path)
        (df, None)
      case "edgelist" =>
        val delim = opts.delimiter
        val skipHeader = opts.header.getOrElse(false)
        val raw = spark.read.textFile(path).rdd
        val lines = if (skipHeader) {
          raw.mapPartitionsWithIndex { (idx, it) => if (idx == 0) it.drop(1) else it }
        } else raw
        val cleaned = lines.map(_.trim).filter(l => l.nonEmpty && !l.startsWith("#"))
        val hasWeight = opts.weightCol.isDefined || {
          val sample = cleaned.take(1).headOption
          sample.exists(s => splitEdgeLine(s, delim).length >= 3)
        }
        val weightName = opts.weightCol.getOrElse("weight")
        val schema = if (hasWeight) {
          StructType(Seq(
            StructField(opts.srcCol, LongType, nullable = false),
            StructField(opts.dstCol, LongType, nullable = false),
            StructField(weightName, DoubleType, nullable = false)
          ))
        } else {
          StructType(Seq(
            StructField(opts.srcCol, LongType, nullable = false),
            StructField(opts.dstCol, LongType, nullable = false)
          ))
        }
        val rows = cleaned.map { line =>
          val parts = splitEdgeLine(line, delim)
          if (hasWeight) {
            val w = if (parts.length >= 3) parts(2).toDouble else 1.0
            org.apache.spark.sql.Row(parts(0).toLong, parts(1).toLong, w)
          } else {
            org.apache.spark.sql.Row(parts(0).toLong, parts(1).toLong)
          }
        }
        (spark.createDataFrame(rows, schema), if (hasWeight) Some(weightName) else None)
      case other =>
        throw new IllegalArgumentException(s"Unsupported input format: $other")
    }
  }

  private def loadVertices(spark: SparkSession, path: String, opts: CliOptions, fmt: String): DataFrame = fmt match {
    case "parquet" => spark.read.parquet(path)
    case "json"    => spark.read.json(path)
    case "csv" =>
      spark.read
        .option("header", opts.header.getOrElse(true).toString)
        .option("sep", opts.delimiter.getOrElse(","))
        .option("inferSchema", "true")
        .csv(path)
    case "edgelist" =>
      val lines = spark.read.textFile(path).rdd.map(_.trim).filter(l => l.nonEmpty && !l.startsWith("#"))
      val rows = lines.map { line =>
        val parts = splitEdgeLine(line, opts.delimiter)
        org.apache.spark.sql.Row(parts(0).toLong)
      }
      spark.createDataFrame(rows, StructType(Seq(StructField(opts.idCol, LongType, nullable = false))))
    case other =>
      throw new IllegalArgumentException(s"Unsupported vertex format: $other")
  }

  private def splitEdgeLine(line: String, delimiter: Option[String]): Array[String] = delimiter match {
    case Some(d) => line.split(java.util.regex.Pattern.quote(d), -1).map(_.trim)
    case None    => line.split("[\\s,]+")
  }

  private def writeEmbeddings(df: DataFrame, opts: CliOptions): Unit = {
    val outputPath = opts.outputPath.get
    val mode = if (opts.overwrite) SaveMode.Overwrite else SaveMode.ErrorIfExists
    opts.outputFormat match {
      case "parquet" => df.write.mode(mode).parquet(outputPath)
      case "json"    => df.write.mode(mode).json(outputPath)
      case "csv" | "tsv" =>
        val sep = if (opts.outputFormat == "tsv") "\t" else ","
        val flat = df.select(
          col(opts.idCol),
          org.apache.spark.sql.functions.concat_ws(
            if (sep == "\t") " " else ";",
            col(opts.outputCol).cast(ArrayType(StringType))
          ).as(opts.outputCol)
        )
        flat.write.mode(mode).option("header", "true").option("sep", sep).csv(outputPath)
      case other =>
        throw new IllegalArgumentException(s"Unsupported output format: $other")
    }
  }

  def main(args: Array[String]): Unit = {
    parseArgs(args) match {
      case Left(err) =>
        System.err.println(s"Error: $err\n")
        System.err.println(usage)
        sys.exit(1)
      case Right(opts) if opts.showHelp =>
        println(usage)
      case Right(opts) =>
        val spark = SparkSession.builder()
          .appName("FastRP")
          .getOrCreate()
        try {
          val started = System.nanoTime()
          val embeddings = run(spark, opts)
          val elapsed = (System.nanoTime() - started) / 1e9
          println(f"Wrote ${embeddings.columns.mkString("[", ", ", "]")} to ${opts.outputPath.get} (${opts.outputFormat}) in $elapsed%.3fs")
        } finally {
          spark.stop()
        }
    }
  }
}
