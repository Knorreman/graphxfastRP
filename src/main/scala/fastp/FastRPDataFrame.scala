package fastp

import org.apache.spark.graphx.{Edge, Graph, VertexId}
import org.apache.spark.ml.linalg.{Vector => MLVector}
import org.apache.spark.mllib.linalg.{Vector => MLLibVector, Vectors => MLLibVectors}
import org.apache.spark.mllib.stat.Statistics
import org.apache.spark.rdd.RDD
import org.apache.spark.sql.DataFrame
import org.apache.spark.sql.functions.{col, udf}
import org.apache.spark.sql.types.{DoubleType, LongType}

/**
 * Spark DataFrame / SQL interface for distributed FastRP embeddings.
 *
 * Defaults follow GraphFrames column conventions (`src`, `dst`, `id`).
 */
object FastRPDataFrame {

  /**
   * Compute FastRP node embeddings from edge (and optional vertex) DataFrames.
   *
   * @param edges         DataFrame containing source, destination, and optional weight columns.
   * @param vertices      Optional DataFrame containing vertex IDs (preserves isolated vertices) and optional feature vectors.
   * @param config        FastRP hyperparameters and algorithm selection.
   * @param srcCol        Source vertex ID column name (default: `"src"`).
   * @param dstCol        Destination vertex ID column name (default: `"dst"`).
   * @param weightCol     Optional edge weight column name (defaults to `1.0` when `None`).
   * @param idCol         Vertex ID column name in `vertices` and the output DataFrame (default: `"id"`).
   * @param featureCol    Optional initial feature vector column in `vertices` (supports `Array[Double]`, `Array[Float]`, ML/MLlib `Vector`).
   * @param outputCol     Name of the output embedding column (default: `"embedding"`).
   * @param undirected    If `true`, emit reverse edges `(dst, src, weight)` for every edge row.
   * @param numPartitions Optional partition count for the constructed GraphX RDDs.
   * @return DataFrame with schema `(idCol: Long, outputCol: Array[Double])`.
   */
  def embed(
      edges: DataFrame,
      vertices: Option[DataFrame] = None,
      config: FastRPConfig = FastRPConfig(),
      srcCol: String = "src",
      dstCol: String = "dst",
      weightCol: Option[String] = None,
      idCol: String = "id",
      featureCol: Option[String] = None,
      outputCol: String = "embedding",
      undirected: Boolean = false,
      numPartitions: Option[Int] = None
  ): DataFrame = {
    require(edges != null, "edges DataFrame must not be null")
    require(numPartitions.forall(_ > 0), s"numPartitions must be > 0, got $numPartitions")
    require(featureCol.isEmpty || vertices.isDefined, "featureCol requires a vertices DataFrame")
    require(edges.columns.contains(srcCol), s"edges DataFrame is missing source column '$srcCol'")
    require(edges.columns.contains(dstCol), s"edges DataFrame is missing destination column '$dstCol'")
    weightCol.foreach { wc =>
      require(edges.columns.contains(wc), s"edges DataFrame is missing weight column '$wc'")
    }
    vertices.foreach { vdf =>
      require(vdf.columns.contains(idCol), s"vertices DataFrame is missing id column '$idCol'")
      featureCol.foreach { fc =>
        require(vdf.columns.contains(fc), s"vertices DataFrame is missing feature column '$fc'")
      }
    }

    val edgeProjection = weightCol match {
      case Some(wc) => edges.select(col(srcCol).cast(LongType), col(dstCol).cast(LongType), col(wc).cast(DoubleType))
      case None     => edges.select(col(srcCol).cast(LongType), col(dstCol).cast(LongType))
    }
    val hasWeights = weightCol.isDefined

    val baseEdges: RDD[Edge[Double]] = edgeProjection.rdd.flatMap { row =>
      if (row.isNullAt(0) || row.isNullAt(1)) {
        throw new IllegalArgumentException(s"Null vertex ID encountered in edges ($srcCol, $dstCol)")
      }
      val src = row.getLong(0)
      val dst = row.getLong(1)
      val w = if (hasWeights) {
        if (row.isNullAt(2)) throw new IllegalArgumentException(s"Null edge weight encountered in column '${weightCol.get}'")
        row.getDouble(2)
      } else 1.0
      if (undirected) Iterator(Edge(src, dst, w), Edge(dst, src, w))
      else Iterator.single(Edge(src, dst, w))
    }
    val edgeRDD = numPartitions match {
      case Some(p) if baseEdges.getNumPartitions != p => baseEdges.repartition(p)
      case _ => baseEdges
    }

    val embeddings: RDD[(VertexId, Array[Double])] = (vertices, featureCol) match {
      case (Some(vdf), Some(fc)) =>
        val featRDD: RDD[(VertexId, Array[Double])] = vdf.select(col(idCol).cast(LongType), col(fc)).rdd.map { row =>
          if (row.isNullAt(0)) throw new IllegalArgumentException(s"Null vertex ID encountered in column '$idCol'")
          if (row.isNullAt(1)) throw new IllegalArgumentException(s"Null feature vector encountered for vertex ${row.getLong(0)}")
          (row.getLong(0), toDoubleArray(row.get(1), fc))
        }
        val partitionedVerts = numPartitions match {
          case Some(p) if featRDD.getNumPartitions != p => featRDD.repartition(p)
          case _ => featRDD
        }
        val graph = Graph(partitionedVerts, edgeRDD, defaultVertexAttr = null.asInstanceOf[Array[Double]])
        FastRP.embedVertices(graph, config)

      case (Some(vdf), None) =>
        val idRDD: RDD[(VertexId, Byte)] = vdf.select(col(idCol).cast(LongType)).rdd.map { row =>
          if (row.isNullAt(0)) throw new IllegalArgumentException(s"Null vertex ID encountered in column '$idCol'")
          (row.getLong(0), 0.toByte)
        }
        val partitionedVerts = numPartitions match {
          case Some(p) if idRDD.getNumPartitions != p => idRDD.repartition(p)
          case _ => idRDD
        }
        val graph = Graph(partitionedVerts, edgeRDD, defaultVertexAttr = 0.toByte)
        FastRP.embedVertices(graph, config)

      case (None, _) =>
        val graph = Graph.fromEdges(edgeRDD, 0.toByte)
        FastRP.embedVertices(graph, config)
    }

    val spark = edges.sparkSession
    import spark.implicits._
    embeddings.toDF(idCol, outputCol)
  }

  /** Zero-mean, unit-variance standardization of an embedding DataFrame column. */
  def standardize(
      embeddings: DataFrame,
      idCol: String = "id",
      embeddingCol: String = "embedding",
      outputCol: String = "embedding"
  ): DataFrame = {
    val rows = embeddings.select(col(idCol).cast(LongType), col(embeddingCol)).rdd.map { row =>
      (row.getLong(0), toDoubleArray(row.get(1), embeddingCol))
    }
    val stats = Statistics.colStats(rows.map { case (_, v) => MLLibVectors.dense(v) })
    val mean = stats.mean.toArray
    val stddev = stats.variance.toArray.map(v => if (v > 0.0) math.sqrt(v) else 1.0)
    val statsBc = embeddings.sparkSession.sparkContext.broadcast((mean, stddev))
    val scaled = rows.map { case (id, v) =>
      val (m, s) = statsBc.value
      val out = new Array[Double](v.length)
      var i = 0
      while (i < v.length) {
        out(i) = (v(i) - m(i)) / s(i)
        i += 1
      }
      (id, out)
    }
    val spark = embeddings.sparkSession
    import spark.implicits._
    scaled.toDF(idCol, outputCol)
  }

  /**
   * Return the k nearest neighbors by cosine distance as a DataFrame ordered ascending by `distance`.
   * Output schema: `(idCol, [labelCol], distance)`.
   */
  def queryKnn(
      embeddings: DataFrame,
      queryVector: Array[Double],
      k: Int = 10,
      idCol: String = "id",
      embeddingCol: String = "embedding",
      labelCol: Option[String] = None,
      excludeSelf: Option[Long] = None
  ): DataFrame = {
    require(k > 0, s"k must be > 0, got $k")
    require(embeddings.columns.contains(idCol), s"embeddings DataFrame is missing id column '$idCol'")
    require(embeddings.columns.contains(embeddingCol), s"embeddings DataFrame is missing embedding column '$embeddingCol'")
    labelCol.foreach { lc =>
      require(embeddings.columns.contains(lc), s"embeddings DataFrame is missing label column '$lc'")
    }

    val queryBc = embeddings.sparkSession.sparkContext.broadcast(queryVector)
    val distanceUdf = udf { (vec: Seq[Double]) =>
      FastRP.cosineDistance(vec.toArray, queryBc.value)
    }
    val filtered = excludeSelf match {
      case Some(selfId) => embeddings.filter(col(idCol) =!= selfId)
      case None         => embeddings
    }
    val projected = labelCol match {
      case Some(lc) => filtered.select(col(idCol), col(lc), distanceUdf(col(embeddingCol)).as("distance"))
      case None     => filtered.select(col(idCol), distanceUdf(col(embeddingCol)).as("distance"))
    }
    projected.orderBy(col("distance").asc).limit(k)
  }

  private def toDoubleArray(value: Any, colName: String): Array[Double] = value match {
    case a: Array[Double] => a
    case a: Array[Float]  =>
      val out = new Array[Double](a.length)
      var i = 0
      while (i < a.length) { out(i) = a(i).toDouble; i += 1 }
      out
    case v: MLVector    => v.toArray
    case v: MLLibVector => v.toArray
    case s: scala.collection.Seq[_] =>
      val out = new Array[Double](s.length)
      var i = 0
      s.foreach { elem =>
        elem match {
          case n: Number => out(i) = n.doubleValue()
          case other     => throw new IllegalArgumentException(s"Unsupported element in column '$colName': $other")
        }
        i += 1
      }
      out
    case other =>
      throw new IllegalArgumentException(s"Unsupported vector type in column '$colName': ${other.getClass.getName}")
  }
}
