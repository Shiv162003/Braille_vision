package com.braillevision.core.vision

import com.braillevision.core.model.Box
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min

/**
 * Splits a frame (or a region of it) into overlapping square tiles for the model.
 *
 * @property inputSize model input side in pixels.
 * @property overlapFraction how much neighbouring tiles overlap, as a fraction of the tile's source size
 *   (0 until 1).
 */
class TilePlanner(val inputSize: Int = ModelSpec.INPUT_SIZE, val overlapFraction: Float = 0.15f) {
    init {
        require(inputSize > 0) { "inputSize must be positive" }
        require(overlapFraction >= 0f && overlapFraction < 1f) { "overlapFraction must be in [0, 1)" }
    }

    /**
     * Tiles covering [roi] (default: the whole frame) at [scale] model pixels per frame pixel, in
     * row-major order (top row first, left to right).
     *
     * Each tile's `sourceSize` is `inputSize / scale`. Tiles overlap by `overlapFraction * sourceSize`;
     * the last tile in each row/column is shifted back so it ends exactly at the region's far edge.
     * Along an axis where the region is shorter than one tile, one tile is used, centred on the region
     * and kept inside the frame; where the whole frame is shorter than one tile, that tile starts at 0
     * (and so hangs past the frame, which the preprocessor handles by edge clamping).
     * [roi] is clipped to the frame; an roi that does not overlap the frame gives an empty list.
     */
    fun plan(frameWidth: Int, frameHeight: Int, scale: Float, roi: Box? = null): List<Tile> {
        require(frameWidth > 0 && frameHeight > 0) { "Frame size must be positive" }
        require(scale > 0f && scale.isFinite()) { "scale must be positive, got $scale" }
        val source = inputSize / scale
        val left = max(0f, roi?.left ?: 0f)
        val top = max(0f, roi?.top ?: 0f)
        val right = min(frameWidth.toFloat(), roi?.right ?: frameWidth.toFloat())
        val bottom = min(frameHeight.toFloat(), roi?.bottom ?: frameHeight.toFloat())
        if (right <= left || bottom <= top) return emptyList()
        val xs = axisPositions(left, right, frameWidth.toFloat(), source)
        val ys = axisPositions(top, bottom, frameHeight.toFloat(), source)
        val tiles = ArrayList<Tile>(xs.size * ys.size)
        for (ty in ys) for (tx in xs) tiles.add(Tile(tx, ty, source, inputSize))
        return tiles
    }

    private fun axisPositions(start: Float, end: Float, frameSize: Float, source: Float): FloatArray {
        val extent = end - start
        if (extent <= source + EPS) {
            if (frameSize <= source + EPS) return floatArrayOf(0f)
            val centred = (start + end) / 2f - source / 2f
            return floatArrayOf(centred.coerceIn(0f, frameSize - source))
        }
        val stride = source * (1f - overlapFraction)
        val n = ceil((extent - source) / stride - EPS).toInt() + 1
        val out = FloatArray(n)
        for (i in 0 until n - 1) out[i] = start + i * stride
        out[n - 1] = end - source
        return out
    }

    private companion object {
        const val EPS = 1e-3f
    }
}
