package com.braillevision.core.vision

import com.braillevision.core.model.DetectedCell
import com.braillevision.core.model.DotPattern

/**
 * Turns the dot model's raw output into [DetectedCell]s in frame pixels.
 *
 * Follows the decoding steps in "The ML model contract" exactly, so results match the Python
 * reference decoder (`ml/braille_dots/decode.py`):
 *
 * 1. Output pixel (i, j) is a peak when its channel-0 value v is >= [centerThreshold], v is strictly
 *    greater than every in-bounds 3 x 3 neighbour that comes earlier in row-major order, and v is >=
 *    every neighbour that comes later (so on a plateau the first pixel in row-major order wins).
 * 2. Sub-pixel offset: `offX = sum(w * dx) / sum(w)`, `offY = sum(w * dy) / sum(w)` over the in-bounds
 *    3 x 3 window of channel-0 values w, with dx, dy in -1..1 (0 when sum(w) <= 0).
 * 3. Centre in input pixels: `((j + 0.5 + offX) * 4, (i + 0.5 + offY) * 4)`.
 * 4. Dot k is raised when channel k at the peak pixel is >= [dotThreshold].
 * 5. Width = ch7 * 64, height = ch8 * 64 input pixels at the peak pixel.
 * 6. Centre mapped to the frame with [Tile.toFrame]; width and height divided by the tile's scale.
 *
 * Confidence is the channel-0 value at the peak; dotProbabilities are the raw channel 1..6 values.
 * Cells are returned in row-major order of their peak pixel.
 *
 * @property centerThreshold minimum heatmap value for a peak.
 * @property dotThreshold minimum probability for a raised dot.
 */
class ModelOutputDecoder(
    val centerThreshold: Float = ModelSpec.CENTER_THRESHOLD,
    val dotThreshold: Float = ModelSpec.DOT_THRESHOLD,
) {
    /**
     * Decodes [output], the model's `[1, 80, 80, 9]` tensor flattened HWC row-major
     * (`index = (i * 80 + j) * 9 + c`), for the region [tile]. Returns cells in frame pixels.
     */
    fun decode(output: FloatArray, tile: Tile): List<DetectedCell> {
        val s = ModelSpec.OUTPUT_SIZE
        val c = ModelSpec.CHANNELS
        require(output.size >= s * s * c) { "output needs ${s * s * c} floats, has ${output.size}" }
        val thr = centerThreshold
        val stride = ModelSpec.OUTPUT_STRIDE.toFloat()
        val invScale = 1f / tile.scale
        val result = ArrayList<DetectedCell>()
        for (i in 0 until s) {
            for (j in 0 until s) {
                val base = (i * s + j) * c
                val v = output[base]
                if (!(v >= thr)) continue
                if (!isPeak(output, i, j, v, s, c)) continue

                var sumW = 0f
                var sumX = 0f
                var sumY = 0f
                for (di in -1..1) {
                    val ni = i + di
                    if (ni < 0 || ni >= s) continue
                    for (dj in -1..1) {
                        val nj = j + dj
                        if (nj < 0 || nj >= s) continue
                        val w = output[(ni * s + nj) * c]
                        sumW += w
                        sumX += w * dj
                        sumY += w * di
                    }
                }
                val offX = if (sumW > 0f) sumX / sumW else 0f
                val offY = if (sumW > 0f) sumY / sumW else 0f
                val inX = (j + 0.5f + offX) * stride
                val inY = (i + 0.5f + offY) * stride

                var bits = 0
                val probs = ArrayList<Float>(6)
                for (k in 1..6) {
                    val p = output[base + k]
                    probs.add(p)
                    if (p >= dotThreshold) bits = bits or (1 shl (k - 1))
                }
                val width = output[base + 7] * ModelSpec.SIZE_SCALE * invScale
                val height = output[base + 8] * ModelSpec.SIZE_SCALE * invScale
                val centre = tile.toFrame(inX, inY)
                result.add(DetectedCell(centre.x, centre.y, width, height, DotPattern(bits), v, probs))
            }
        }
        return result
    }

    private fun isPeak(output: FloatArray, i: Int, j: Int, v: Float, s: Int, c: Int): Boolean {
        for (di in -1..1) {
            val ni = i + di
            if (ni < 0 || ni >= s) continue
            for (dj in -1..1) {
                if (di == 0 && dj == 0) continue
                val nj = j + dj
                if (nj < 0 || nj >= s) continue
                val n = output[(ni * s + nj) * c]
                val earlier = di < 0 || (di == 0 && dj < 0)
                if (earlier) {
                    if (!(v > n)) return false
                } else {
                    if (!(v >= n)) return false
                }
            }
        }
        return true
    }
}
