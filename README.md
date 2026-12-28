# graphxfastRP
## [FastRP](https://arxiv.org/pdf/1908.11512.pdf) algorithm implemented in Apache Spark / GraphX

# Build
```bash
sbt clean package
```

# Usage

## 1. Scala / GraphX API (`FastRP` & `FastRPConfig`)

```scala
import fastp.{FastRP, FastRPAlgorithm, FastRPConfig}
import fastp.FastRP._

// Immutable config (case class or fluent builder), validated upfront
val config = FastRPConfig(
  dimensions = 256,
  weights = Seq(0.0, 0.0, 1.0, 1.0, 0.5, 0.1, 0.025),
  sparsity = 3,
  r0 = 0.0001,
  useVertexFeatures = true, // uses Array[Double] vertex attrs if present
  seed = 42L,
  algorithm = FastRPAlgorithm.AggregateMessages // or FastRPAlgorithm.Pregel
)

// Equivalent fluent builder style
val builderConfig = FastRPConfig.builder()
  .withDimensions(128)
  .withWeights(0.0, 1.0, 0.5, 0.25)
  .withR0(0.1)
  .withSeed(42L)

// Run embedding (returns Graph[Array[Double], Double])
val embeddedGraph = FastRP.embed(graph, config)

// Or pass builderConfig using the implicit syntax / vertices-only helper
val viaImplicit = graph.fastRP(builderConfig)
val rawEmbeddings = FastRP.embedVertices(graph, builderConfig)

// Zero-mean, unit-variance standardization (safe for zero-variance columns)
val embeddings = FastRP.standardize(rawEmbeddings).cache()

// Typed KNN search (returns values instead of printing)
val queryVec: Array[Double] = embeddings.lookup(targetVertexId).head

// Unlabeled: Array[(VertexId, Double)]
val nearestIds: Array[(Long, Double)] =
  FastRP.queryKnn(embeddings, queryVec, k = 10, excludeSelf = Some(targetVertexId))

// Labeled: Array[KnnResult[String]] with (vertexId, value, distance)
val nearestSites: Array[FastRP.KnnResult[String]] =
  FastRP.queryKnn(embeddings, graph.vertices, queryVec, k = 10, excludeSelf = Some(targetVertexId))

nearestSites.foreach { r =>
  println(s"${r.value} (id=${r.vertexId}) dist=${r.distance}")
}
```

> Legacy methods `fastRPAM`, `fastRPPregel`, and `query_knn` remain available as `@deprecated` forwarders.

## 2. Spark DataFrame / SQL API (`FastRPDataFrame`)

Uses GraphFrames column conventions (`src`, `dst`, `id`) by default and returns standard Spark `DataFrame`s:

```scala
import fastp.{FastRPConfig, FastRPDataFrame}

// Minimal: edge DataFrame with (src, dst) columns
val embeddingsDf = FastRPDataFrame.embed(
  edges = edgesDf,
  config = FastRPConfig(dimensions = 128, weights = Seq(0.0, 1.0, 0.5))
)
// Output schema: (id: Long, embedding: Array[Double])

// Full: weighted edges, undirected expansion, isolated vertices + initial ML Vector / Array features
val richEmbeddingsDf = FastRPDataFrame.embed(
  edges = edgesDf,
  vertices = Some(verticesDf),
  config = FastRPConfig(dimensions = 256, r0 = 0.0001, useVertexFeatures = true),
  srcCol = "from_id",
  dstCol = "to_id",
  weightCol = Some("weight"),
  idCol = "node_id",
  featureCol = Some("features"), // Array[Double], Array[Float], or Spark ML/MLlib Vector
  outputCol = "embedding",
  undirected = true,
  numPartitions = Some(16)
)

// Standardize and query KNN as DataFrames
val scaledDf = FastRPDataFrame.standardize(richEmbeddingsDf, idCol = "node_id")

val withLabels = scaledDf.join(labelsDf, Seq("node_id"))
val neighborsDf = FastRPDataFrame.queryKnn(
  embeddings = withLabels,
  queryVector = queryVec,
  k = 10,
  idCol = "node_id",
  embeddingCol = "embedding",
  labelCol = Some("domain"),
  excludeSelf = Some(targetVertexId)
)
// Output schema: (node_id: Long, domain: String, distance: Double)
```

## 3. Unified CLI / `spark-submit` Runner (`fastp.FastRPApp`)

Edgelist → Parquet (undirected, standardized):

```bash
spark-submit --class fastp.FastRPApp graphxfastRP.jar \
  --edges=data/edges.tsv \
  --format=edgelist \
  --undirected=true \
  --dimensions=256 \
  --weights=0.0,0.0,1.0,1.0,0.5,0.1,0.025 \
  --r0=0.0001 \
  --standardize=true \
  --num-partitions=16 \
  --output=data/embeddings.parquet \
  --output-format=parquet \
  --overwrite
```

CSV with custom columns, weights, and initial vertex features → JSON:

```bash
spark-submit --class fastp.FastRPApp graphxfastRP.jar \
  --edges=data/edges.csv \
  --vertices=data/nodes.parquet \
  --src-col=from_id --dst-col=to_id --weight-col=w \
  --id-col=node_id --feature-col=features \
  --dimensions=128 --weights=0.5,0.25,0.1 \
  --output=data/out.json --output-format=json --overwrite
```

Existing GraphX `objectFile` directory (e.g., CommonCrawl 10k) → TSV:

```bash
spark-submit --class fastp.FastRPApp graphxfastRP.jar \
  --graph-path=data/commoncrawl/processed/www10k \
  --undirected=true \
  --num-partitions=16 \
  --output=data/www10k_embeddings.tsv \
  --output-format=tsv \
  --overwrite
```

Run `--help` for the full flag list:

```bash
sbt "runMain fastp.FastRPApp --help"
```

# [Commoncrawl](https://commoncrawl.org/2017/05/hostgraph-2017-feb-mar-apr-crawls/) results
Download ranks.txt, vertices.txt and edges.txt. Point the *path_xx* to the correct files in CommonCrawlDatasets object.
Also change the *save_pathxxx* to where you want the final files. Then run the CommonCrawlDatasets object to preprocess the graph.

The paper uses top 10k and top 200k vertices based on Harmonic Centrality.
