package com.braillevision.core.reading

import com.braillevision.core.layout.BrailleLine
import com.braillevision.core.layout.LineAssembler
import com.braillevision.core.model.DetectedCell
import com.braillevision.core.model.DotPattern
import com.braillevision.core.model.Point
import kotlin.math.abs
import kotlin.math.sqrt

/**
 * The cells of the page, kept across frames.
 *
 * The page does not change while it is being read, so every cell the detector finds is kept and refined frame
 * after frame: its position and size are averaged, and each dot's probability is averaged too, so a dot read
 * wrongly once is corrected by later frames (voting). The finger hides the cells under it; those cells are
 * kept, never removed. Cells seen only once and not seen again for [PRUNE_AFTER_MS] are dropped as false
 * positives.
 *
 * Matching is greedy and one-to-one: detections are taken best confidence first, each one takes the nearest
 * mapped cell still free within `matchFactor * mapped width`, and each mapped cell is matched at most once
 * per update.
 *
 * Not thread-safe: call it from one thread, or under a lock (the app serialises access).
 *
 * @property matchFactor a detection matches a mapped cell when their centres are closer than
 *   matchFactor * the mapped cell's width.
 * @property minObservations a mapped cell is stable once it has been seen in at least this many frames.
 * @property driftCorrection when true, a small movement of the whole page in the frame is corrected by
 *   shifting the map (see [update]).
 */
class PageMap(
    val matchFactor: Float = 0.5f,
    val minObservations: Int = 2,
    val driftCorrection: Boolean = true,
) {
    private class Entry(
        val id: Int,
        var cx: Float,
        var cy: Float,
        var width: Float,
        var height: Float,
        var confidence: Float,
        val dotProbabilities: FloatArray,
        var observations: Int,
        var lastSeenMs: Long,
    ) {
        fun toMapped(): MappedCell {
            var bits = 0
            for (k in 0 until 6) if (dotProbabilities[k] >= DOT_THRESHOLD) bits = bits or (1 shl k)
            val cell = DetectedCell(
                cx = cx, cy = cy, width = width, height = height,
                pattern = DotPattern(bits),
                confidence = confidence,
                dotProbabilities = dotProbabilities.toList(),
            )
            return MappedCell(id, cell, observations, lastSeenMs)
        }
    }

    private val entries = ArrayList<Entry>()
    private var nextId = 1

    /** Increases on every change to the map, so callers in this module can cache derived data. */
    internal var revision: Long = 0L
        private set

    /** Number of cells in the map, stable or not. */
    val size: Int get() = entries.size

    /**
     * Merges one frame of detections into the map.
     *
     * - Detections within [occluderRadius] of [occluder] (the fingertip) are ignored, and mapped cells there
     *   are never matched or removed: the finger hides them, it doesn't delete them.
     * - Drift: when [driftCorrection] is on and at least 5 detections match mapped cells (searched within
     *   0.75 * mapped width), and their median offset from the mapped cells is larger than 0.25 * median cell
     *   width, the whole map is shifted by that offset first (the phone moved a little).
     * - A detection matches a mapped cell when the centres are closer than [matchFactor] * mapped width.
     * - Matched: running average of position, size, confidence and dot probabilities (the vote), and the
     *   pattern re-thresholded at 0.5; observations + 1. The average weighs at most the last
     *   [AVERAGE_WINDOW] frames, so it can still follow small changes.
     * - Unmatched: added as a new cell with observations = 1.
     * - Cells with one observation not seen for [PRUNE_AFTER_MS] (and not under the occluder) are removed.
     *
     * @return how many detections matched, how many were added, and the drift shift applied, if any.
     */
    fun update(
        cells: List<DetectedCell>,
        timestampMs: Long,
        occluder: Point? = null,
        occluderRadius: Float = 0f,
    ): MapUpdate {
        revision++
        val hidden: (Float, Float) -> Boolean = { x, y ->
            occluder != null && occluderRadius > 0f && dist(x, y, occluder.x, occluder.y) < occluderRadius
        }
        val detections = cells
            .filter { !hidden(it.cx, it.cy) }
            .sortedByDescending { it.confidence }
        val candidates = entries.filter { !hidden(it.cx, it.cy) }

        var shift: Point? = null
        if (driftCorrection && candidates.isNotEmpty() && detections.size >= MIN_DRIFT_MATCHES) {
            val pairs = match(detections, candidates, DRIFT_SEARCH_FACTOR)
            if (pairs.size >= MIN_DRIFT_MATCHES) {
                val dx = median(pairs.map { (d, e) -> d.cx - e.cx })
                val dy = median(pairs.map { (d, e) -> d.cy - e.cy })
                val medianWidth = median(pairs.map { it.second.width })
                if (sqrt(dx * dx + dy * dy) > DRIFT_MIN_FRACTION * medianWidth) {
                    for (e in entries) {
                        e.cx += dx
                        e.cy += dy
                    }
                    shift = Point(dx, dy)
                }
            }
        }

        // After a shift, cells that moved under the finger stay hidden; recompute the candidates.
        val finalCandidates = if (shift == null) candidates else entries.filter { !hidden(it.cx, it.cy) }
        val pairs = match(detections, finalCandidates, matchFactor)
        // Tracked by identity: two detections equal by value are still two detections.
        val matchedIdentity = java.util.IdentityHashMap<DetectedCell, Unit>()
        for ((d, e) in pairs) {
            merge(e, d, timestampMs)
            matchedIdentity[d] = Unit
        }
        var added = 0
        for (d in detections) {
            if (matchedIdentity.containsKey(d)) continue
            entries.add(
                Entry(
                    id = nextId++,
                    cx = d.cx, cy = d.cy, width = d.width, height = d.height,
                    confidence = d.confidence,
                    dotProbabilities = FloatArray(6) { d.dotProbabilities[it] },
                    observations = 1,
                    lastSeenMs = timestampMs,
                ),
            )
            added++
        }

        entries.removeAll { e ->
            e.observations == 1 && timestampMs - e.lastSeenMs > PRUNE_AFTER_MS && !hidden(e.cx, e.cy)
        }
        return MapUpdate(matched = pairs.size, added = added, shift = shift)
    }

    /** Stable cells (observations >= [minObservations]), in the order they were first seen. */
    fun stableCells(): List<MappedCell> =
        entries.filter { it.observations >= minObservations }.map { it.toMapped() }

    /** Every cell in the map, stable or not, in the order they were first seen. */
    fun allCells(): List<MappedCell> = entries.map { it.toMapped() }

    /**
     * The stable cell at [point]: the one whose box, expanded by [slackFactor] * its width and height on each
     * side, contains the point. When several do, the nearest centre wins. Null when none does.
     */
    fun cellAt(point: Point, slackFactor: Float = 0.35f): MappedCell? {
        var best: Entry? = null
        var bestDist = Float.MAX_VALUE
        for (e in entries) {
            if (e.observations < minObservations) continue
            val halfW = e.width / 2f + slackFactor * e.width
            val halfH = e.height / 2f + slackFactor * e.height
            if (abs(point.x - e.cx) > halfW || abs(point.y - e.cy) > halfH) continue
            val d = dist(point.x, point.y, e.cx, e.cy)
            if (d < bestDist) {
                bestDist = d
                best = e
            }
        }
        return best?.toMapped()
    }

    /** The stable cells grouped into lines by [assembler], top to bottom, each line left to right. */
    fun lines(assembler: LineAssembler = LineAssembler()): List<BrailleLine> =
        assembler.assemble(stableCells().map { it.cell })

    /** Removes every cell. Ids keep counting up, so an old id never names a new cell. */
    fun clear() {
        entries.clear()
        revision++
    }

    private fun merge(e: Entry, d: DetectedCell, timestampMs: Long) {
        val n = minOf(e.observations + 1, AVERAGE_WINDOW).toFloat()
        e.cx += (d.cx - e.cx) / n
        e.cy += (d.cy - e.cy) / n
        e.width += (d.width - e.width) / n
        e.height += (d.height - e.height) / n
        e.confidence += (d.confidence - e.confidence) / n
        for (k in 0 until 6) {
            e.dotProbabilities[k] += (d.dotProbabilities[k] - e.dotProbabilities[k]) / n
        }
        e.observations++
        e.lastSeenMs = timestampMs
    }

    /**
     * Greedy one-to-one matching. [detections] must already be sorted best confidence first; each takes the
     * nearest free mapped cell within factor * mapped width.
     */
    private fun match(
        detections: List<DetectedCell>,
        mapped: List<Entry>,
        factor: Float,
    ): List<Pair<DetectedCell, Entry>> {
        val used = HashSet<Int>()
        val out = ArrayList<Pair<DetectedCell, Entry>>()
        for (d in detections) {
            var best: Entry? = null
            var bestDist = Float.MAX_VALUE
            for (e in mapped) {
                if (e.id in used) continue
                val dd = dist(d.cx, d.cy, e.cx, e.cy)
                if (dd < factor * e.width && dd < bestDist) {
                    bestDist = dd
                    best = e
                }
            }
            if (best != null) {
                used.add(best.id)
                out.add(d to best)
            }
        }
        return out
    }

    /** Constants used by [PageMap]. */
    companion object {
        /** A cell seen only once and not seen again for this long is removed as a false positive. */
        const val PRUNE_AFTER_MS = 3000L

        /** The running average weighs at most this many frames. */
        const val AVERAGE_WINDOW = 20

        /** Averaged dot probability at or above which a dot counts as raised. */
        const val DOT_THRESHOLD = 0.5f

        private const val MIN_DRIFT_MATCHES = 5
        private const val DRIFT_MIN_FRACTION = 0.25f
        private const val DRIFT_SEARCH_FACTOR = 0.75f

        private fun dist(x1: Float, y1: Float, x2: Float, y2: Float): Float {
            val dx = x1 - x2
            val dy = y1 - y2
            return sqrt(dx * dx + dy * dy)
        }

        private fun median(values: List<Float>): Float {
            val s = values.sorted()
            val m = s.size / 2
            return if (s.size % 2 == 1) s[m] else (s[m - 1] + s[m]) / 2f
        }
    }
}
