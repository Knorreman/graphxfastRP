package fastp

import dev.ludovic.netlib.blas.BLAS
import org.apache.spark.graphx.{Edge, Graph, PartitionStrategy, VertexId}
import org.apache.spark.rdd.RDD
import org.apache.spark.storage.StorageLevel
import org.apache.spark.{HashPartitioner, Partitioner, TaskContext}

import scala.collection.mutable.{ArrayBuffer, ArrayBuilder, LongMap}
import scala.util.Sorting

/**
 * Fully distributed Spark/GraphX FastRP propagation using:
 * - Primitive packed EdgePartition2D shuffling (when input partitions have high vertex replication)
 * - Partition-local primitive CSR blocks with 4-way destination-row unrolling
 * - Precomputed flat-buffer vertex/edge routing (no driver collection or vertex broadcast)
 * - Single running accumulator state (avoids partialResults / O(T^2) lineage re-reads)
 */
private[fastp] object DistributedFastRP {
  private val CheckpointInterval = 3
  private val ReplicationThresholdFactor = 1.35

  private final class DirectPartitioner(override val numPartitions: Int) extends Partitioner {
    override def getPartition(key: Any): Int = key.asInstanceOf[Int]
    override def equals(other: Any): Boolean = other match {
      case that: DirectPartitioner => that.numPartitions == numPartitions
      case _ => false
    }
    override def hashCode(): Int = numPartitions
  }

  private final class VertexMeta(
      val vids: Array[Long],
      val inDegree: Array[Int],
      val srcTargets: Array[Int],
      val srcLocalIndices: Array[Array[Int]],
      val dstSources: Array[Int],
      val dstLocalIndices: Array[Array[Int]]
  ) extends Serializable

  private final class EdgeBlock(
      val numSrc: Int,
      val numDst: Int,
      val srcPartOffsets: Array[Int],
      val dstPartOffsets: Array[Int],
      val dstOffsets: Array[Int],
      val srcIdx: Array[Int],
      val edgeWeights: Array[Double],
      val srcIdsByPart: Array[(Int, Array[Long])],
      val dstIdsByPart: Array[(Int, Array[Long])],
      val dstDegsByPart: Array[(Int, Array[Int])]
  ) extends Serializable {
    def releaseRoutingIds(): EdgeBlock =
      new EdgeBlock(numSrc, numDst, srcPartOffsets, dstPartOffsets, dstOffsets, srcIdx, edgeWeights,
        Array.empty, Array.empty, Array.empty)
  }

  private final class PackedEdges(
      val srcIds: Array[Long],
      val dstIds: Array[Long],
      val weights: Array[Double]
  ) extends Serializable

  /** Accumulates primitive edges and lazily allocates the weight array only when a non-unit weight appears. */
  private final class EdgeBuffer {
    private val src = new ArrayBuilder.ofLong
    private val dst = new ArrayBuilder.ofLong
    private var weights: ArrayBuilder.ofDouble = _
    var count: Int = 0

    def add(s: Long, d: Long, w: Double): Unit = {
      src += s
      dst += d
      if (weights == null && w != 1.0) ensureWeights()
      if (weights != null) weights += w
      count += 1
    }

    def addChunk(cSrc: Array[Long], cDst: Array[Long], cW: Array[Double]): Unit = {
      src ++= cSrc
      dst ++= cDst
      if (weights == null && cW.nonEmpty) ensureWeights()
      if (weights != null) {
        if (cW.nonEmpty) weights ++= cW
        else appendUnitWeights(cSrc.length)
      }
      count += cSrc.length
    }

    def toPackedEdges: PackedEdges =
      new PackedEdges(src.result(), dst.result(), weightArray)

    def toEdgeBlock(vPart: HashPartitioner, numVParts: Int): EdgeBlock =
      buildEdgeBlockFromArrays(src.result(), dst.result(), weightArray, vPart, numVParts)

    private def ensureWeights(): Unit = {
      weights = new ArrayBuilder.ofDouble
      appendUnitWeights(count)
    }

    private def appendUnitWeights(n: Int): Unit = {
      var j = 0
      while (j < n) { weights += 1.0; j += 1 }
    }

    private def weightArray: Array[Double] =
      if (weights == null) Array.emptyDoubleArray else weights.result()
  }

  def run(
      initialized: Graph[Array[Double], Double],
      weights: Array[Double],
      r0: Double
  ): Graph[Array[Double], Double] = {
    if (weights.isEmpty) {
      return initialized.mapVertices((_, v) => scaleNormalized(v, r0))
    }

    val sc = initialized.vertices.sparkContext
    val vPart = initialized.vertices.partitioner match {
      case Some(hp: HashPartitioner) => hp
      case _ => new HashPartitioner(math.max(1, initialized.vertices.getNumPartitions))
    }
    val numVParts = vPart.numPartitions
    val numEParts = math.max(1, initialized.edges.getNumPartitions)
    val vDirect = new DirectPartitioner(numVParts)
    val eDirect = new DirectPartitioner(numEParts)

    val rawVerts: RDD[(VertexId, Array[Double])] =
      initialized.vertices.partitioner match {
        case Some(`vPart`) => initialized.vertices
        case _ => initialized.vertices.partitionBy(vPart)
      }

    val initialPartitions = packInitialVertices(rawVerts, r0)
    val persistedEdgeBlocks = ArrayBuffer.empty[RDD[(Int, EdgeBlock)]]
    val persistedState = ArrayBuffer.empty[RDD[(Array[Double], Array[Double])]]

    val initialEdgeBlocks = initialized.edges
      .mapPartitionsWithIndex { (ep, it) => Iterator.single((ep, buildEdgeBlockFromEdges(it, vPart, numVParts))) }
      .persist(StorageLevel.MEMORY_AND_DISK)
    persistedEdgeBlocks += initialEdgeBlocks

    var vertexMeta: RDD[(VertexMeta, Int)] = null
    try {
      val activeRawEdgeBlocks =
        if (shouldRepartition2D(initialEdgeBlocks, initialPartitions, numEParts, weights.length)) {
          val blocks2D = repartitionTo2D(initialized.edges, vPart, numVParts, numEParts, eDirect)
          persistedEdgeBlocks += blocks2D
          blocks2D.foreachPartition(_ => ())
          initialEdgeBlocks.unpersist(blocking = false)
          blocks2D
        } else initialEdgeBlocks

      vertexMeta = buildVertexMeta(activeRawEdgeBlocks, initialPartitions, vDirect)
      val edgeBlocks = activeRawEdgeBlocks.mapValues(_.releaseRoutingIds()).persist(StorageLevel.MEMORY_AND_DISK)
      persistedEdgeBlocks += edgeBlocks

      val dim = vertexMeta.map(_._2).reduce((a, b) => if (a == 0) b else a)
      edgeBlocks.foreachPartition(_ => ())
      activeRawEdgeBlocks.unpersist(blocking = false)

      if (dim == 0) {
        val emptyOut = initialPartitions.flatMap { case (vids, _, _, _) =>
          vids.iterator.map(id => (id, Array.emptyDoubleArray))
        }.persist(StorageLevel.MEMORY_AND_DISK)
        emptyOut.foreachPartition(_ => ())
        return initialized.outerJoinVertices(emptyOut) { (_, _, v) => v.getOrElse(Array.emptyDoubleArray) }
      }

      var state = initialPartitions
        .map { case (_, current, accum, _) => (current, accum) }
        .persist(StorageLevel.MEMORY_AND_DISK)
      persistedState += state
      state.foreachPartition(_ => ())
      initialPartitions.unpersist(blocking = false)

      val checkpointEnabled = sc.getCheckpointDir.nonEmpty
      var iter = 0
      while (iter < weights.length) {
        val weight = weights(iter)
        val prevState = state

        val toEdges = packSourceBlocks(vertexMeta, prevState, dim, eDirect)
        val toVertices = multiplyEdgeBlocks(edgeBlocks, toEdges, dim, numVParts, vDirect)
        val nextState = mergeDestinationBlocks(vertexMeta, prevState, toVertices, dim, numEParts, weight)

        if (checkpointEnabled && (iter + 1) % CheckpointInterval == 0) {
          nextState.checkpoint()
        }
        persistedState += nextState
        nextState.foreachPartition(_ => ())
        prevState.unpersist(blocking = false)
        state = nextState
        iter += 1
      }

      // Materialize finalVertices BEFORE finally unpersists state & vertexMeta,
      // otherwise the caller's action would recompute the entire DAG from shuffle files.
      val finalVertices = materializeFinalVertices(vertexMeta, state, dim)
      initialized.outerJoinVertices(finalVertices) { (_, _, v) => v.get }
    } finally {
      persistedEdgeBlocks.foreach(_.unpersist(blocking = false))
      if (vertexMeta != null) vertexMeta.unpersist(blocking = false)
      initialPartitions.unpersist(blocking = false)
      persistedState.foreach(_.unpersist(blocking = false))
    }
  }

  private def packInitialVertices(
      rawVerts: RDD[(VertexId, Array[Double])],
      r0: Double
  ): RDD[(Array[Long], Array[Double], Array[Double], Int)] =
    rawVerts.mapPartitions { it =>
      val vidBuilder = new ArrayBuilder.ofLong
      val vecBuilder = ArrayBuilder.make[Array[Double]]
      while (it.hasNext) {
        val (id, vec) = it.next()
        vidBuilder += id
        vecBuilder += vec
      }
      val vids = vidBuilder.result()
      val vecs = vecBuilder.result()
      val nV = vids.length
      val dim = if (nV == 0) 0 else vecs(0).length
      var i = 1
      while (i < nV) {
        require(vecs(i).length == dim, s"Inconsistent vector dimension for vertex ${vids(i)}: ${vecs(i).length} != $dim")
        i += 1
      }
      val current = new Array[Double](nV * dim)
      val accum = new Array[Double](nV * dim)
      val blas = if (r0 != 0.0 && nV > 0) BLAS.getInstance() else null
      i = 0
      while (i < nV) {
        val off = i * dim
        System.arraycopy(vecs(i), 0, current, off, dim)
        if (r0 != 0.0) addNormalizedScaled(accum, off, current, off, dim, r0, blas)
        i += 1
      }
      Iterator.single((vids, current, accum, dim))
    }.persist(StorageLevel.MEMORY_AND_DISK)

  /**
   * Triggers a one-time packed primitive EdgePartition2D shuffle when P >= 4,
   * there are >= 3 iterations, and vertex replication significantly exceeds a 2D grid.
   */
  private def shouldRepartition2D(
      initialEdgeBlocks: RDD[(Int, EdgeBlock)],
      initialPartitions: RDD[(Array[Long], Array[Double], Array[Double], Int)],
      numEParts: Int,
      numIters: Int
  ): Boolean = {
    if (numEParts < 4 || numIters < 3) return false
    val (sumSrc, sumDst, maxSrc) = initialEdgeBlocks.map { case (_, b) =>
      (b.numSrc.toLong, b.numDst.toLong, b.numSrc.toLong)
    }.reduce((a, b) => (a._1 + b._1, a._2 + b._2, math.max(a._3, b._3)))
    val totalVerts = initialPartitions.map(_._1.length.toLong).sum()
    val expected2D = 2.0 * math.ceil(math.sqrt(numEParts.toDouble))
    val actualRep = if (totalVerts > 0) (sumSrc + sumDst).toDouble / totalVerts else 0.0
    maxSrc > 0 && actualRep > expected2D * ReplicationThresholdFactor
  }

  private def repartitionTo2D(
      edges: RDD[Edge[Double]],
      vPart: HashPartitioner,
      numVParts: Int,
      numEParts: Int,
      eDirect: DirectPartitioner
  ): RDD[(Int, EdgeBlock)] = {
    val packedTo2D = edges.mapPartitions { it =>
      val buffers = Array.fill(numEParts)(new EdgeBuffer)
      while (it.hasNext) {
        val e = it.next()
        val ep = PartitionStrategy.EdgePartition2D.getPartition(e.srcId, e.dstId, numEParts)
        buffers(ep).add(e.srcId, e.dstId, e.attr)
      }
      val out = ArrayBuilder.make[(Int, PackedEdges)]
      var ep = 0
      while (ep < numEParts) {
        if (buffers(ep).count > 0) out += ((ep, buffers(ep).toPackedEdges))
        ep += 1
      }
      out.result().iterator
    }.partitionBy(eDirect)

    packedTo2D.mapPartitionsWithIndex { (ep, it) =>
      val buffer = new EdgeBuffer
      while (it.hasNext) {
        val (_, chunk) = it.next()
        buffer.addChunk(chunk.srcIds, chunk.dstIds, chunk.weights)
      }
      Iterator.single((ep, buffer.toEdgeBlock(vPart, numVParts)))
    }.persist(StorageLevel.MEMORY_AND_DISK)
  }

  private def buildVertexMeta(
      activeRawEdgeBlocks: RDD[(Int, EdgeBlock)],
      initialPartitions: RDD[(Array[Long], Array[Double], Array[Double], Int)],
      vDirect: DirectPartitioner
  ): RDD[(VertexMeta, Int)] = {
    val srcRequests = activeRawEdgeBlocks.flatMap { case (ep, block) =>
      block.srcIdsByPart.iterator.map { case (vp, ids) => (vp, (ep, ids)) }
    }.partitionBy(vDirect)

    val dstRequests = activeRawEdgeBlocks.flatMap { case (ep, block) =>
      val idsByPart = block.dstIdsByPart
      val degsByPart = block.dstDegsByPart
      idsByPart.indices.iterator.map { idx =>
        val (vp, ids) = idsByPart(idx)
        (vp, (ep, ids, degsByPart(idx)._2))
      }
    }.partitionBy(vDirect)

    initialPartitions.zipPartitions(srcRequests, dstRequests, preservesPartitioning = true) {
      (vIt, srcIt, dstIt) =>
        val (vids, _, _, dim) = vIt.next()
        val nV = vids.length
        val lookup = new LongMap[Int](math.max(16, nV * 2))
        var i = 0
        while (i < nV) { lookup.update(vids(i), i); i += 1 }

        val srcList = ArrayBuilder.make[(Int, Array[Int])]
        while (srcIt.hasNext) {
          val (_, (ep, reqIds)) = srcIt.next()
          srcList += ((ep, mapToLocalIndices(reqIds, lookup)))
        }
        val srcArr = srcList.result()
        Sorting.quickSort(srcArr)(Ordering.by(_._1))

        val inDegree = new Array[Int](nV)
        val dstList = ArrayBuilder.make[(Int, Array[Int])]
        while (dstIt.hasNext) {
          val (_, (ep, reqIds, reqDegs)) = dstIt.next()
          val localIdxs = mapToLocalIndices(reqIds, lookup)
          var k = 0
          while (k < localIdxs.length) {
            val li = localIdxs(k)
            if (li >= 0) inDegree(li) += reqDegs(k)
            k += 1
          }
          dstList += ((ep, localIdxs))
        }
        val dstArr = dstList.result()
        Sorting.quickSort(dstArr)(Ordering.by(_._1))

        val meta = new VertexMeta(
          vids = vids,
          inDegree = inDegree,
          srcTargets = srcArr.map(_._1),
          srcLocalIndices = srcArr.map(_._2),
          dstSources = dstArr.map(_._1),
          dstLocalIndices = dstArr.map(_._2)
        )
        Iterator.single((meta, dim))
    }.persist(StorageLevel.MEMORY_AND_DISK)
  }

  private def mapToLocalIndices(reqIds: Array[Long], lookup: LongMap[Int]): Array[Int] = {
    val localIdxs = new Array[Int](reqIds.length)
    var k = 0
    while (k < reqIds.length) {
      localIdxs(k) = lookup.getOrElse(reqIds(k), -1)
      k += 1
    }
    localIdxs
  }

  private def packSourceBlocks(
      vertexMeta: RDD[(VertexMeta, Int)],
      prevState: RDD[(Array[Double], Array[Double])],
      dim: Int,
      eDirect: DirectPartitioner
  ): RDD[(Int, (Int, Array[Double]))] =
    vertexMeta.zipPartitions(prevState, preservesPartitioning = true) { (metaIt, stateIt) =>
      val (meta, _) = metaIt.next()
      val (current, _) = stateIt.next()
      val vp = TaskContext.getPartitionId()
      val targets = meta.srcTargets
      val indicesArr = meta.srcLocalIndices
      val out = new Array[(Int, (Int, Array[Double]))](targets.length)
      var t = 0
      while (t < targets.length) {
        val idxs = indicesArr(t)
        val buf = new Array[Double](idxs.length * dim)
        var k = 0
        while (k < idxs.length) {
          val li = idxs(k)
          if (li >= 0) System.arraycopy(current, li * dim, buf, k * dim, dim)
          k += 1
        }
        out(t) = (targets(t), (vp, buf))
        t += 1
      }
      out.iterator
    }.partitionBy(eDirect)

  private def multiplyEdgeBlocks(
      edgeBlocks: RDD[(Int, EdgeBlock)],
      toEdges: RDD[(Int, (Int, Array[Double]))],
      dim: Int,
      numVParts: Int,
      vDirect: DirectPartitioner
  ): RDD[(Int, (Int, Array[Double]))] =
    edgeBlocks.zipPartitions(toEdges, preservesPartitioning = true) { (blockIt, msgIt) =>
      val (ep, block) = blockIt.next()
      if (block.numDst == 0) {
        Iterator.empty
      } else {
        val srcFlat = new Array[Double](block.numSrc * dim)
        val srcOffsets = block.srcPartOffsets
        while (msgIt.hasNext) {
          val (_, (vp, buf)) = msgIt.next()
          System.arraycopy(buf, 0, srcFlat, srcOffsets(vp) * dim, buf.length)
        }

        val dstFlat = new Array[Double](block.numDst * dim)
        val dstOffsets = block.dstOffsets
        val srcIdx = block.srcIdx
        val edgeWeights = block.edgeWeights
        val weighted = edgeWeights.nonEmpty

        var d = 0
        while (d < block.numDst) {
          val start = dstOffsets(d)
          val end = dstOffsets(d + 1)
          val dOff = d * dim
          var e = start
          if (weighted) {
            while (e < end) {
              val w = edgeWeights(e)
              if (w == 1.0) addUnscaled(dstFlat, dOff, srcFlat, srcIdx(e) * dim, dim)
              else if (w != 0.0) addScaled(dstFlat, dOff, srcFlat, srcIdx(e) * dim, dim, w)
              e += 1
            }
          } else {
            val limit4 = end - 3
            while (e < limit4) {
              addUnscaled4(
                dstFlat, dOff, srcFlat,
                srcIdx(e) * dim,
                srcIdx(e + 1) * dim,
                srcIdx(e + 2) * dim,
                srcIdx(e + 3) * dim,
                dim
              )
              e += 4
            }
            while (e < end) {
              addUnscaled(dstFlat, dOff, srcFlat, srcIdx(e) * dim, dim)
              e += 1
            }
          }
          d += 1
        }

        val dstPartOffsets = block.dstPartOffsets
        val out = ArrayBuilder.make[(Int, (Int, Array[Double]))]
        var vp = 0
        while (vp < numVParts) {
          val start = dstPartOffsets(vp)
          val end = dstPartOffsets(vp + 1)
          if (end > start) {
            val len = (end - start) * dim
            val slice = new Array[Double](len)
            System.arraycopy(dstFlat, start * dim, slice, 0, len)
            out += ((vp, (ep, slice)))
          }
          vp += 1
        }
        out.result().iterator
      }
    }.partitionBy(vDirect)

  private def mergeDestinationBlocks(
      vertexMeta: RDD[(VertexMeta, Int)],
      prevState: RDD[(Array[Double], Array[Double])],
      toVertices: RDD[(Int, (Int, Array[Double]))],
      dim: Int,
      numEParts: Int,
      weight: Double
  ): RDD[(Array[Double], Array[Double])] =
    vertexMeta.zipPartitions(prevState, toVertices, preservesPartitioning = true) {
      (metaIt, stateIt, msgIt) =>
        val (meta, _) = metaIt.next()
        val (current, accum) = stateIt.next()
        val nV = meta.vids.length
        val inDegree = meta.inDegree
        val next = current.clone()

        var i = 0
        while (i < nV) {
          if (inDegree(i) > 0) java.util.Arrays.fill(next, i * dim, (i + 1) * dim, 0.0)
          i += 1
        }

        val dstSources = meta.dstSources
        val dstLocalIndices = meta.dstLocalIndices
        val epToSlot = new Array[Int](numEParts)
        java.util.Arrays.fill(epToSlot, -1)
        var s = 0
        while (s < dstSources.length) { epToSlot(dstSources(s)) = s; s += 1 }

        while (msgIt.hasNext) {
          val (_, (ep, slice)) = msgIt.next()
          val slot = epToSlot(ep)
          if (slot >= 0) {
            val idxs = dstLocalIndices(slot)
            var k = 0
            while (k < idxs.length) {
              val li = idxs(k)
              if (li >= 0) addUnscaled(next, li * dim, slice, k * dim, dim)
              k += 1
            }
          }
        }

        val nextAccum = if (weight == 0.0) accum else accum.clone()
        val blas = if (weight != 0.0 && nV > 0) BLAS.getInstance() else null
        i = 0
        while (i < nV) {
          val off = i * dim
          val deg = inDegree(i)
          if (deg > 0) {
            val invDeg = 1.0 / deg
            var d = 0
            while (d < dim) { next(off + d) *= invDeg; d += 1 }
          }
          if (weight != 0.0) addNormalizedScaled(nextAccum, off, next, off, dim, weight, blas)
          i += 1
        }
        Iterator.single((next, nextAccum))
    }.persist(StorageLevel.MEMORY_AND_DISK)

  private def materializeFinalVertices(
      vertexMeta: RDD[(VertexMeta, Int)],
      state: RDD[(Array[Double], Array[Double])],
      dim: Int
  ): RDD[(VertexId, Array[Double])] = {
    val result = vertexMeta.zipPartitions(state, preservesPartitioning = true) { (metaIt, stateIt) =>
      val (meta, _) = metaIt.next()
      val (_, accum) = stateIt.next()
      val vids = meta.vids
      val out = new Array[(VertexId, Array[Double])](vids.length)
      var i = 0
      while (i < vids.length) {
        val vec = new Array[Double](dim)
        System.arraycopy(accum, i * dim, vec, 0, dim)
        out(i) = (vids(i), vec)
        i += 1
      }
      out.iterator
    }.persist(StorageLevel.MEMORY_AND_DISK)
    result.foreachPartition(_ => ())
    result
  }

  private def buildEdgeBlockFromEdges(
      edges: Iterator[Edge[Double]],
      vPart: HashPartitioner,
      numVParts: Int
  ): EdgeBlock = {
    val buffer = new EdgeBuffer
    while (edges.hasNext) {
      val e = edges.next()
      buffer.add(e.srcId, e.dstId, e.attr)
    }
    if (buffer.count == 0) emptyEdgeBlock(numVParts)
    else buffer.toEdgeBlock(vPart, numVParts)
  }

  private def buildEdgeBlockFromArrays(
      rawSrc: Array[Long],
      rawDst: Array[Long],
      rawW: Array[Double],
      vPart: HashPartitioner,
      numVParts: Int
  ): EdgeBlock = {
    val count = rawSrc.length
    if (count == 0) return emptyEdgeBlock(numVParts)
    val weighted = rawW.nonEmpty

    val (srcIds, srcPartOffsets, srcMap, srcIdsByPart) = buildPartitionedIds(rawSrc, vPart, numVParts)
    val (dstIds, dstPartOffsets, dstMap, dstIdsByPart) = buildPartitionedIds(rawDst, vPart, numVParts)
    val numDst = dstIds.length

    val dstOffsets = new Array[Int](numDst + 1)
    var i = 0
    while (i < count) { dstOffsets(dstMap(rawDst(i)) + 1) += 1; i += 1 }
    var p = 1
    while (p <= numDst) { dstOffsets(p) += dstOffsets(p - 1); p += 1 }

    val insert = dstOffsets.clone()
    val srcIdx = new Array[Int](count)
    val edgeWeights = if (weighted) new Array[Double](count) else Array.emptyDoubleArray
    i = 0
    while (i < count) {
      val d = dstMap(rawDst(i))
      val pos = insert(d)
      srcIdx(pos) = srcMap(rawSrc(i))
      if (weighted) edgeWeights(pos) = rawW(i)
      insert(d) = pos + 1
      i += 1
    }

    val dstDegsByPart = dstIdsByPart.map { case (vp, _) =>
      val start = dstPartOffsets(vp)
      val end = dstPartOffsets(vp + 1)
      val degs = new Array[Int](end - start)
      var k = start
      while (k < end) { degs(k - start) = dstOffsets(k + 1) - dstOffsets(k); k += 1 }
      (vp, degs)
    }

    new EdgeBlock(
      numSrc = srcIds.length,
      numDst = numDst,
      srcPartOffsets = srcPartOffsets,
      dstPartOffsets = dstPartOffsets,
      dstOffsets = dstOffsets,
      srcIdx = srcIdx,
      edgeWeights = edgeWeights,
      srcIdsByPart = srcIdsByPart,
      dstIdsByPart = dstIdsByPart,
      dstDegsByPart = dstDegsByPart
    )
  }

  private def emptyEdgeBlock(numVParts: Int): EdgeBlock =
    new EdgeBlock(
      0, 0,
      new Array[Int](numVParts + 1),
      new Array[Int](numVParts + 1),
      Array(0),
      Array.emptyIntArray,
      Array.emptyDoubleArray,
      Array.empty,
      Array.empty,
      Array.empty
    )

  private def buildPartitionedIds(
      rawIds: Array[Long],
      vPart: HashPartitioner,
      numVParts: Int
  ): (Array[Long], Array[Int], LongMap[Int], Array[(Int, Array[Long])]) = {
    val buckets = Array.fill(numVParts)(new ArrayBuilder.ofLong)
    val seen = new LongMap[Boolean](math.min(1 << 18, math.max(16, rawIds.length / 4)))
    var i = 0
    while (i < rawIds.length) {
      val id = rawIds(i)
      if (!seen.contains(id)) {
        seen.update(id, true)
        buckets(vPart.getPartition(id)) += id
      }
      i += 1
    }

    val partOffsets = new Array[Int](numVParts + 1)
    val byPart = ArrayBuilder.make[(Int, Array[Long])]
    var vp = 0
    var total = 0
    while (vp < numVParts) {
      val ids = buckets(vp).result()
      if (ids.nonEmpty) {
        java.util.Arrays.sort(ids)
        byPart += ((vp, ids))
        total += ids.length
      }
      partOffsets(vp + 1) = total
      vp += 1
    }

    val allIds = new Array[Long](total)
    val lookup = new LongMap[Int](math.max(16, total * 2))
    val byPartArr = byPart.result()
    var b = 0
    while (b < byPartArr.length) {
      val (part, ids) = byPartArr(b)
      val base = partOffsets(part)
      System.arraycopy(ids, 0, allIds, base, ids.length)
      var k = 0
      while (k < ids.length) { lookup.update(ids(k), base + k); k += 1 }
      b += 1
    }
    (allIds, partOffsets, lookup, byPartArr)
  }

  private def addUnscaled(dst: Array[Double], dstOff: Int, src: Array[Double], srcOff: Int, len: Int): Unit = {
    var i = 0
    while (i < len) { dst(dstOff + i) += src(srcOff + i); i += 1 }
  }

  private def addUnscaled4(
      dst: Array[Double], dstOff: Int, src: Array[Double],
      s0: Int, s1: Int, s2: Int, s3: Int, len: Int
  ): Unit = {
    var i = 0
    while (i < len) {
      dst(dstOff + i) += src(s0 + i) + src(s1 + i) + src(s2 + i) + src(s3 + i)
      i += 1
    }
  }

  private def addScaled(dst: Array[Double], dstOff: Int, src: Array[Double], srcOff: Int, len: Int, scale: Double): Unit = {
    var i = 0
    while (i < len) { dst(dstOff + i) += src(srcOff + i) * scale; i += 1 }
  }

  private def addNormalizedScaled(
      dst: Array[Double], dstOff: Int, src: Array[Double], srcOff: Int,
      len: Int, weight: Double, blas: BLAS
  ): Unit = {
    val norm = blas.dnrm2(len, src, srcOff, 1)
    val inv = if (norm == 0.0) 1.0 else 1.0 / norm
    var i = 0
    while (i < len) { dst(dstOff + i) += (src(srcOff + i) * inv) * weight; i += 1 }
  }

  private def scaleNormalized(v: Array[Double], weight: Double): Array[Double] = {
    val result = new Array[Double](v.length)
    if (weight != 0.0) addNormalizedScaled(result, 0, v, 0, v.length, weight, BLAS.getInstance())
    result
  }
}
