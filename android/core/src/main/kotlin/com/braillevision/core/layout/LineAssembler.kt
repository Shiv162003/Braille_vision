package com.braillevision.core.layout

import com.braillevision.core.model.DetectedCell
import kotlin.math.abs
import kotlin.math.atan
import kotlin.math.cos
import kotlin.math.sin

/**
 * Groups detected cells into lines of Braille and finds the gaps between words.
 *
 * How it works:
 * 1. Estimates the page tilt as the median slope from each cell to its nearest neighbour on the right
 *    (only neighbours within about 20 degrees of horizontal count).
 * 2. Rotates the centres by that angle so lines become horizontal, sorts them by y and starts a new
 *    line wherever consecutive y values differ by >= `lineGapFactor * median cell height`.
 * 3. Refines the tilt with a pooled least-squares fit inside the lines found, and groups again.
 * 4. Orders each line by x and inserts one [LineToken.Space] where the gap between consecutive centres
 *    is > `wordGapFactor * pitch`. The pitch is the line's lower-median neighbour distance, capped at
 *    1.2 x the page's pitch (lower median of the gaps in all lines with >= 3 cells) so that a line made
 *    only of one-letter words still gets its spaces. A line with fewer than 3 cells uses the page's
 *    pitch, or `1.4 * median cell width` (over all cells) when the page has too few gaps to measure.
 *
 * Works for pages tilted by up to about 15 degrees and for lines of very different lengths.
 *
 * @property lineGapFactor vertical separation between lines, as a fraction of the median cell height.
 * @property wordGapFactor gap that counts as a word break, as a multiple of the cell pitch.
 */
class LineAssembler(val lineGapFactor: Float = 0.6f, val wordGapFactor: Float = 1.6f) {

    /** Groups [cells] into lines, top to bottom, each ordered left to right. Empty input gives an empty list. */
    fun assemble(cells: List<DetectedCell>): List<BrailleLine> {
        if (cells.isEmpty()) return emptyList()
        val n = cells.size
        val xs = FloatArray(n) { cells[it].cx }
        val ys = FloatArray(n) { cells[it].cy }
        val medianWidth = median(FloatArray(n) { cells[it].width }).takeIf { it > 0f } ?: 1f
        var medianHeight = median(FloatArray(n) { cells[it].height })
        if (!(medianHeight > 0f)) medianHeight = medianWidth
        val lineGap = lineGapFactor * medianHeight

        val slope0 = neighbourSlope(xs, ys)
        var groups = group(xs, ys, slope0, lineGap)
        val slope1 = pooledSlope(xs, ys, groups) ?: slope0
        if (abs(slope1 - slope0) > 1e-4f) groups = group(xs, ys, slope1, lineGap)
        val angle = atan(slope1.toDouble())
        val c = cos(angle).toFloat()
        val s = sin(angle).toFloat()

        // Each line's cells in reading order, with the along-line coordinate after removing the tilt.
        val ordered = groups.map { members ->
            members.map { it to (c * xs[it] + s * ys[it]) }.sortedBy { it.second }
        }
        val lineGaps = ordered.map { along ->
            FloatArray(maxOf(0, along.size - 1)) { along[it + 1].second - along[it].second }
        }
        // Page-wide pitch from lines with >= 3 cells, so a line of short words still finds its gaps.
        val pooled = lineGaps.filter { it.size >= 2 }.flatMap { it.asIterable() }.toFloatArray()
        val pagePitch = if (pooled.size >= 3) lowerMedian(pooled) else null

        return ordered.mapIndexed { li, along ->
            val gaps = lineGaps[li]
            val pitch = if (along.size >= 3) {
                val own = lowerMedian(gaps.copyOf())
                if (pagePitch != null) minOf(own, PAGE_PITCH_SLACK * pagePitch) else own
            } else {
                pagePitch ?: (1.4f * medianWidth)
            }
            val limit = wordGapFactor * pitch
            val tokens = ArrayList<LineToken>(along.size + 4)
            for ((k, pair) in along.withIndex()) {
                if (k > 0 && gaps[k - 1] > limit) tokens.add(LineToken.Space)
                tokens.add(LineToken.Cell(cells[pair.first]))
            }
            BrailleLine(tokens)
        }
    }

    /** Lines as lists of cell indices, top to bottom, for the given tilt slope (dy/dx). */
    private fun group(xs: FloatArray, ys: FloatArray, slope: Float, lineGap: Float): List<List<Int>> {
        val angle = atan(slope.toDouble())
        val c = cos(angle).toFloat()
        val s = sin(angle).toFloat()
        val n = xs.size
        val across = FloatArray(n) { -s * xs[it] + c * ys[it] }
        val order = (0 until n).sortedBy { across[it] }
        val groups = ArrayList<MutableList<Int>>()
        var current = mutableListOf(order[0])
        for (k in 1 until n) {
            val idx = order[k]
            if (across[idx] - across[order[k - 1]] >= lineGap) {
                groups.add(current)
                current = mutableListOf()
            }
            current.add(idx)
        }
        groups.add(current)
        return groups
    }

    /** Median slope from each cell to its nearest neighbour on the right within ~20 degrees; 0 if none. */
    private fun neighbourSlope(xs: FloatArray, ys: FloatArray): Float {
        val n = xs.size
        val slopes = ArrayList<Float>(n)
        for (a in 0 until n) {
            var best = -1
            var bestD = Float.MAX_VALUE
            for (b in 0 until n) {
                if (a == b) continue
                val dx = xs[b] - xs[a]
                if (dx <= 0f) continue
                val dy = ys[b] - ys[a]
                if (abs(dy) > MAX_SLOPE * dx) continue
                val d = dx * dx + dy * dy
                if (d < bestD) {
                    bestD = d; best = b
                }
            }
            if (best >= 0) slopes.add((ys[best] - ys[a]) / (xs[best] - xs[a]))
        }
        if (slopes.isEmpty()) return 0f
        return median(slopes.toFloatArray())
    }

    /** Least-squares slope pooled over lines with >= 3 cells, or null when there is not enough data. */
    private fun pooledSlope(xs: FloatArray, ys: FloatArray, groups: List<List<Int>>): Float? {
        var sxy = 0.0
        var sxx = 0.0
        for (g in groups) {
            if (g.size < 3) continue
            var mx = 0.0
            var my = 0.0
            for (i in g) {
                mx += xs[i]; my += ys[i]
            }
            mx /= g.size; my /= g.size
            for (i in g) {
                val dx = xs[i] - mx
                sxy += dx * (ys[i] - my)
                sxx += dx * dx
            }
        }
        if (sxx <= 1e-6) return null
        val slope = (sxy / sxx).toFloat()
        return if (abs(slope) <= MAX_SLOPE) slope else null
    }

    private companion object {
        /** tan(about 20 degrees): steeper neighbour pairs are not treated as being on one line. */
        const val MAX_SLOPE = 0.36f

        /** A line's own pitch may be at most this much larger than the page's (perspective). */
        const val PAGE_PITCH_SLACK = 1.2f

        /** The lower median: the middle value, or the smaller of the two middle values. */
        fun lowerMedian(values: FloatArray): Float {
            if (values.isEmpty()) return 0f
            values.sort()
            return values[(values.size - 1) / 2]
        }

        fun median(values: FloatArray): Float {
            if (values.isEmpty()) return 0f
            values.sort()
            val n = values.size
            return if (n % 2 == 1) values[n / 2] else (values[n / 2 - 1] + values[n / 2]) / 2f
        }
    }
}
