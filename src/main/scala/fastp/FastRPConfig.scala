package fastp

sealed trait FastRPAlgorithm extends Serializable

object FastRPAlgorithm {
  /** Distributed partition-local CSR propagation (default, recommended). */
  case object AggregateMessages extends FastRPAlgorithm

  /** Legacy GraphX Pregel propagation. */
  case object Pregel extends FastRPAlgorithm

  def parse(name: String): FastRPAlgorithm = name.trim.toLowerCase match {
    case "am" | "aggregatemessages" | "aggregate_messages" | "distributed" => AggregateMessages
    case "pregel" => Pregel
    case other => throw new IllegalArgumentException(s"Unknown FastRP algorithm '$other' (expected: am, pregel)")
  }
}

/**
 * Immutable configuration for FastRP embedding generation.
 *
 * @param dimensions        Output embedding dimensionality (used when generating random seed vectors).
 * @param weights           Per-iteration weights for hops 1..k. Empty sequence returns only the r0 term.
 * @param sparsity          Sparsity factor s for Achlioptas-style sparse random projection (1/2s, 1-1/s, 1/2s).
 * @param r0                Weight applied to the normalized initial (hop-0) vertex vectors.
 * @param useVertexFeatures When true and the graph's vertex attribute is Array[Double], use it as the initial vector.
 * @param seed              XOR salt combined with each vertex ID when generating deterministic random seeds.
 * @param algorithm         Propagation engine (`AggregateMessages` or `Pregel`).
 */
final case class FastRPConfig(
    dimensions: Int = FastRPConfig.DefaultDimensions,
    weights: Seq[Double] = FastRPConfig.DefaultWeights,
    sparsity: Int = FastRPConfig.DefaultSparsity,
    r0: Double = 0.0,
    useVertexFeatures: Boolean = true,
    seed: Long = 0L,
    algorithm: FastRPAlgorithm = FastRPAlgorithm.AggregateMessages
) extends Serializable {
  require(dimensions > 0, s"dimensions must be > 0, got $dimensions")
  require(sparsity >= 1, s"sparsity must be >= 1, got $sparsity")
  require(r0.isFinite, s"r0 must be finite, got $r0")
  require(weights != null, "weights must not be null")
  require(weights.forall(_.isFinite), s"all weights must be finite, got ${weights.mkString("[", ", ", "]")}")

  def withDimensions(dimensions: Int): FastRPConfig = copy(dimensions = dimensions)
  def withWeights(weights: Double*): FastRPConfig = copy(weights = weights.toVector)
  def withWeights(weights: Array[Double]): FastRPConfig = copy(weights = weights.toVector)
  def withSparsity(sparsity: Int): FastRPConfig = copy(sparsity = sparsity)
  def withR0(r0: Double): FastRPConfig = copy(r0 = r0)
  def withUseVertexFeatures(enabled: Boolean): FastRPConfig = copy(useVertexFeatures = enabled)
  def withSeed(seed: Long): FastRPConfig = copy(seed = seed)
  def withAlgorithm(algorithm: FastRPAlgorithm): FastRPConfig = copy(algorithm = algorithm)
}

object FastRPConfig {
  val DefaultDimensions: Int = 256
  val DefaultWeights: Seq[Double] = Vector(0.0, 0.0, 1.0, 1.0, 0.5, 0.1, 0.025)
  val DefaultSparsity: Int = 3

  def builder(): FastRPConfig = FastRPConfig()
}
