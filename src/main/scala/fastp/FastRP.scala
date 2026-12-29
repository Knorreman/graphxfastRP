package fastp

import dev.ludovic.netlib.blas.BLAS
import org.apache.spark.SparkContext
import org.apache.spark.broadcast.Broadcast
import org.apache.spark.graphx.{EdgeDirection, EdgeTriplet, Graph, VertexId, VertexRDD}
import org.apache.spark.mllib.linalg.Vectors
import org.apache.spark.mllib.stat.Statistics
import org.apache.spark.rdd.RDD

import scala.reflect.ClassTag
import scala.util.Random

object FastRP {
  private lazy val blas: BLAS = BLAS.getInstance()

  final case class KnnResult[VD](vertexId: VertexId, value: VD, distance: Double)

  implicit final class FastRPGraphOps[A](private val graph: Graph[A, Double]) extends AnyVal {
    def fastRP(config: FastRPConfig = FastRPConfig()): Graph[Array[Double], Double] =
      FastRP.embed(graph, config)
  }

  /** Compute FastRP node embeddings on a GraphX graph using the supplied configuration. */
  def embed[A](graph: Graph[A, Double], config: FastRPConfig = FastRPConfig()): Graph[Array[Double], Double] = {
    val initializedGraph = createInitialVector(graph, config.sparsity, config.dimensions, config.useVertexFeatures, config.seed)
    val weightsArray = config.weights.toArray
    config.algorithm match {
      case FastRPAlgorithm.AggregateMessages =>
        DistributedFastRP.run(initializedGraph, weightsArray, config.r0)
      case FastRPAlgorithm.Pregel =>
        fastRPPregelImpl(initializedGraph, config.dimensions, weightsArray, config.r0)
    }
  }

  /** Convenience helper returning only the vertex embeddings RDD. */
  def embedVertices[A](graph: Graph[A, Double], config: FastRPConfig = FastRPConfig()): VertexRDD[Array[Double]] =
    embed(graph, config).vertices

  /** Zero-mean, unit-variance column standardization for embedding vectors (safe for zero-variance columns). */
  def standardize(embeddings: VertexRDD[Array[Double]]): VertexRDD[Array[Double]] = {
    val statsBc = embeddings.sparkContext.broadcast(standardizationStats(embeddings))
    embeddings.mapValues { x =>
      val (m, s) = statsBc.value
      applyStandardization(x, m, s)
    }
  }

  private[fastp] def standardizationStats(rows: RDD[(VertexId, Array[Double])]): (Array[Double], Array[Double]) = {
    val stats = Statistics.colStats(rows.map { case (_, v) => Vectors.dense(v) })
    val mean = stats.mean.toArray
    val stddev = stats.variance.toArray.map(v => if (v > 0.0) math.sqrt(v) else 1.0)
    (mean, stddev)
  }

  private[fastp] def applyStandardization(vec: Array[Double], mean: Array[Double], stddev: Array[Double]): Array[Double] = {
    val result = new Array[Double](vec.length)
    var i = 0
    while (i < vec.length) {
      result(i) = (vec(i) - mean(i)) / stddev(i)
      i += 1
    }
    result
  }

  /** Return the k nearest vertices by cosine distance (ascending), optionally excluding a vertex ID. */
  def queryKnn(
      embeddings: VertexRDD[Array[Double]],
      queryVector: Array[Double],
      k: Int = 10,
      excludeSelf: Option[VertexId] = None
  ): Array[(VertexId, Double)] = {
    require(k > 0, s"k must be > 0, got $k")
    withBroadcastQuery(embeddings.sparkContext, queryVector) { queryBc =>
      scoredEmbeddings(embeddings, queryBc, excludeSelf)
        .takeOrdered(k)(Ordering.by[(VertexId, Double), Double](_._2))
    }
  }

  /** Return the k nearest labeled vertices by cosine distance (ascending), optionally excluding a vertex ID. */
  def queryKnn[VD: ClassTag](
      embeddings: VertexRDD[Array[Double]],
      labels: VertexRDD[VD],
      queryVector: Array[Double],
      k: Int,
      excludeSelf: Option[VertexId]
  ): Array[KnnResult[VD]] = {
    require(k > 0, s"k must be > 0, got $k")
    withBroadcastQuery(embeddings.sparkContext, queryVector) { queryBc =>
      scoredEmbeddings(embeddings, queryBc, excludeSelf)
        .innerJoin(labels) { (id, dist, label) => KnnResult(id, label, dist) }
        .values
        .takeOrdered(k)(Ordering.by[KnnResult[VD], Double](_.distance))
    }
  }

  private def withBroadcastQuery[A](sc: SparkContext, queryVector: Array[Double])(f: Broadcast[Array[Double]] => A): A = {
    val queryBc = sc.broadcast(queryVector)
    try f(queryBc)
    finally queryBc.destroy()
  }

  private def scoredEmbeddings(
      embeddings: VertexRDD[Array[Double]],
      queryBc: Broadcast[Array[Double]],
      excludeSelf: Option[VertexId]
  ): VertexRDD[Double] = {
    val filtered = excludeSelf match {
      case Some(selfId) => embeddings.filter { case (id, _) => id != selfId }
      case None => embeddings
    }
    filtered.mapValues(arr => cosineDistance(arr, queryBc.value))
  }

  /** Return the k nearest labeled vertices by cosine distance (ascending). */
  def queryKnn[VD: ClassTag](
      embeddings: VertexRDD[Array[Double]],
      labels: VertexRDD[VD],
      queryVector: Array[Double],
      k: Int
  ): Array[KnnResult[VD]] = queryKnn(embeddings, labels, queryVector, k, excludeSelf = None)

  @deprecated("Use FastRP.embed(graph, FastRPConfig(...)) instead", "0.2.0")
  def fastRPAM[A](graph: Graph[A, Double], dimensions: Int, weights: Array[Double], sparsity: Int = 3, r0: Double = 0.0, initOrNot: Boolean = true): Graph[Array[Double], Double] = {
    val config = FastRPConfig(
      dimensions = dimensions,
      weights = weights.toVector,
      sparsity = sparsity,
      r0 = r0,
      useVertexFeatures = initOrNot,
      algorithm = FastRPAlgorithm.AggregateMessages
    )
    embed(graph, config)
  }

  @deprecated("Use FastRP.embed(graph, FastRPConfig(..., algorithm = FastRPAlgorithm.Pregel)) instead", "0.2.0")
  def fastRPPregel[A](graph: Graph[A, Double], dimensions: Int, weights: Array[Double], sparsity: Int = 3, r0: Double = 0.0, initOrNot: Boolean = true): Graph[Array[Double], Double] = {
    val config = FastRPConfig(
      dimensions = dimensions,
      weights = weights.toVector,
      sparsity = sparsity,
      r0 = r0,
      useVertexFeatures = initOrNot,
      algorithm = FastRPAlgorithm.Pregel
    )
    embed(graph, config)
  }

  @deprecated("Use FastRP.queryKnn instead, which returns results rather than printing to stdout", "0.2.0")
  def query_knn(vectorRDD: VertexRDD[Array[Double]], domains: VertexRDD[String], k: Int = 10, query_array: Array[Double]): Unit = {
    queryKnn(vectorRDD, domains, query_array, k + 1).foreach { r =>
      println((r.distance, (r.vertexId, r.value)))
    }
  }

  private def createInitialVector[A](
      graph: Graph[A, Double],
      sparsity: Int,
      dimensions: Int,
      initOrNot: Boolean,
      seed: Long
  ): Graph[Array[Double], Double] = {
    val coeff = math.sqrt(sparsity)
    graph.mapVertices((id, v) => {
      v match {
        case arr: Array[Double] if initOrNot => arr
        case _ =>
          val random = new Random(id ^ seed)
          generateSparseSeedBLAS(dimensions, coeff, sparsity, random)
      }
    })
  }

  private def fastRPPregelImpl(initializedGraph: Graph[Array[Double], Double], dimensions: Int, weights: Array[Double], r0: Double = 0.0): Graph[Array[Double], Double] = {
    val sc: SparkContext = initializedGraph.vertices.sparkContext
    val newWeights: Array[Double] = r0 +: weights
    val weightsBc: Broadcast[Array[Double]] = sc.broadcast(newWeights)

    val firstMsg = FastRPMessage(0, Array.fill(dimensions)(0.0), 1)

    val sendMsg = { (triplet: EdgeTriplet[FastRPVertex, Double]) =>
      Iterator((triplet.dstId, FastRPMessage(triplet.srcAttr.iteration,
        multiplyVectorByScalar(triplet.srcAttr.embedding, triplet.attr), 1)))
    }

    val mergeMsg = { (msg1: FastRPMessage, msg2: FastRPMessage) =>
      FastRPMessage(msg1.iteration, addVectors(msg1.vector, msg2.vector), msg1.degreeCount + msg2.degreeCount)
    }

    val vprog = { (_: VertexId, vertexAttr: FastRPVertex, msg: FastRPMessage) =>
      val avgVector = if (msg.iteration == 0) {
        vertexAttr.embedding
      } else {
        multiplyVectorByScalar(msg.vector, 1.0 / msg.degreeCount)
      }
      val wi = weightsBc.value(msg.iteration)
      val aggrEmbedding = multiplyVectorByScalar(normalize(avgVector), wi)
      FastRPVertex(vertexAttr.iteration + 1, addVectors(aggrEmbedding, vertexAttr.aggrEmbedding), avgVector)
    }

    val pregelGraph: Graph[FastRPVertex, Double] = initializedGraph
      .mapVertices((_, v) => FastRPVertex(0, Array.fill(dimensions)(0.0), v))

    val finishedGraph: Graph[FastRPVertex, Double] = pregelGraph
      .pregel(initialMsg = firstMsg,
        maxIterations = weightsBc.value.length - 1,
        activeDirection = EdgeDirection.Either)(vprog, sendMsg, mergeMsg)

    finishedGraph.mapVertices((_, v) => v.aggrEmbedding)
  }

  def euclideanDistance(v1: Array[Double], v2: Array[Double]): Double = {
    require(v1.length == v2.length, "Both input vectors should have the same length")
    val dotProduct = blas.ddot(v1.length, v1, 1, v2, 1)
    val norm1 = blas.dnrm2(v1.length, v1, 1)
    val norm2 = blas.dnrm2(v2.length, v2, 1)
    Math.sqrt(norm1 * norm1 + norm2 * norm2 - 2 * dotProduct)
  }

  def cosineDistance(v1: Array[Float], v2: Array[Float]): Float = {
    require(v1.length == v2.length, "Both input vectors should have the same length")
    val dotProduct = blas.sdot(v1.length, v1, 1, v2, 1)
    val norm1 = blas.snrm2(v1.length, v1, 1)
    val norm2 = blas.snrm2(v2.length, v2, 1)
    val cosineSimilarity = dotProduct / (norm1 * norm2)
    1.0f - cosineSimilarity
  }

  def cosineDistance(v1: Array[Double], v2: Array[Double]): Double = {
    require(v1.length == v2.length, "Both input vectors should have the same length")
    val dotProduct = blas.ddot(v1.length, v1, 1, v2, 1)
    val norm1 = blas.dnrm2(v1.length, v1, 1)
    val norm2 = blas.dnrm2(v2.length, v2, 1)
    val cosineSimilarity = dotProduct / (norm1 * norm2)
    1.0 - cosineSimilarity
  }

  def normalize(v: Array[Double]): Array[Double] = {
    val result = v.clone()
    val norm = blas.dnrm2(result.length, result, 1)
    if (norm != 0.0) blas.dscal(result.length, 1.0 / norm, result, 1)
    result
  }

  def addVectors(a: Array[Double], b: Array[Double]): Array[Double] = {
    val result = a.clone()
    blas.daxpy(result.length, 1.0, b, 1, result, 1)
    result
  }

  def multiplyVectorByScalar(v: Array[Double], scalar: Double): Array[Double] = {
    val result = v.clone()
    blas.dscal(result.length, scalar, result, 1)
    result
  }

  def generateSparseSeedBLAS(dimensions: Int, coeff: Double, sparsity: Int, random: Random): Array[Double] = {
    val vec = Array.fill(dimensions)(0.0)
    var i = 0
    while (i < dimensions) {
      val r = random.nextDouble()
      if (r < 0.5 / sparsity) vec(i) = coeff
      else if (r < 1.0 / sparsity) vec(i) = -coeff
      i += 1
    }
    vec
  }

  def generateDenseSeedBLAS(dimensions: Int, random: Random): Array[Double] = {
    val vec = Array.fill(dimensions)(0.0)
    var i = 0
    while (i < dimensions) {
      vec(i) = random.nextGaussian()
      i += 1
    }
    vec
  }

  case class FastRPMessage(iteration: Int, vector: Array[Double], degreeCount: Int)

  case class FastRPVertex(iteration: Int, aggrEmbedding: Array[Double], embedding: Array[Double])
}
