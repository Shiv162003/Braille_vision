package com.braillevision.core.vision

import com.braillevision.core.model.DetectedCell

/**
 * Picks the tile scale (model pixels per frame pixel) so Braille cells reach the model at the size it
 * was trained on.
 *
 * @property targetCellHeight preferred cell box height in model input pixels.
 * @property minScale lowest scale allowed.
 * @property maxScale highest scale allowed.
 * @param initialScale scale to start from and to return to on [reset], clamped to [minScale, maxScale].
 */
class ScaleController(
    val targetCellHeight: Float = 34f,
    val minScale: Float = 0.3f,
    val maxScale: Float = 2.0f,
    initialScale: Float = 1.0f,
) {
    init {
        require(targetCellHeight > 0f) { "targetCellHeight must be positive" }
        require(minScale > 0f && maxScale >= minScale) { "Need 0 < minScale <= maxScale" }
    }

    private val startScale = initialScale.coerceIn(minScale, maxScale)

    /** The current scale. */
    var scale: Float = startScale
        private set

    /**
     * Moves the scale toward `targetCellHeight / median(cell height in frame pixels)`, changing it by at
     * most x1.5 or /1.5 per call, then clamps it to [minScale, maxScale]. Does nothing with fewer than
     * [MIN_CELLS] cells or a non-positive median height. Returns the new scale.
     */
    fun update(cells: List<DetectedCell>): Float {
        if (cells.size < MIN_CELLS) return scale
        val heights = FloatArray(cells.size) { cells[it].height }
        heights.sort()
        val n = heights.size
        val median = if (n % 2 == 1) heights[n / 2] else (heights[n / 2 - 1] + heights[n / 2]) / 2f
        if (!(median > 0f)) return scale
        val desired = targetCellHeight / median
        val ratio = (desired / scale).coerceIn(1f / MAX_STEP, MAX_STEP)
        scale = (scale * ratio).coerceIn(minScale, maxScale)
        return scale
    }

    /** Returns to the initial scale. */
    fun reset() {
        scale = startScale
    }

    /** Constants for [ScaleController]. */
    companion object {
        /** Fewest cells needed before the scale changes. */
        const val MIN_CELLS = 5

        /** Largest factor the scale can change by in one update. */
        const val MAX_STEP = 1.5f
    }
}
