package com.braillevision.core.vision

/**
 * Turns one tile of a [GrayFrame] into the model's float input.
 *
 * Keeps small lookup tables between calls so [fill] allocates nothing after the first call with a
 * given input size. Not thread-safe: use one instance per thread.
 */
class FramePreprocessor {
    private var x0 = IntArray(0)
    private var x1 = IntArray(0)
    private var wx = FloatArray(0)

    /**
     * Fills [out] (`inputSize * inputSize` floats, row-major) with the tile's pixels divided by 255.
     *
     * Input pixel (i = row, j = column) samples the frame bilinearly at the centre of that input pixel:
     * `fx = tile.x + (j + 0.5) / scale - 0.5`, `fy = tile.y + (i + 0.5) / scale - 0.5`. Sample
     * positions outside the frame clamp to the nearest edge pixel.
     */
    fun fill(frame: GrayFrame, tile: Tile, out: FloatArray) {
        val n = tile.inputSize
        require(out.size >= n * n) { "out needs ${n * n} floats, has ${out.size}" }
        if (x0.size != n) {
            x0 = IntArray(n); x1 = IntArray(n); wx = FloatArray(n)
        }
        val inv = 1f / tile.scale
        val w = frame.width
        val h = frame.height
        val maxX = (w - 1).toFloat()
        val maxY = (h - 1).toFloat()
        val cx0 = x0
        val cx1 = x1
        val cwx = wx
        for (j in 0 until n) {
            var fx = tile.x + (j + 0.5f) * inv - 0.5f
            if (fx < 0f) fx = 0f else if (fx > maxX) fx = maxX
            val ix = fx.toInt()
            cx0[j] = ix
            cx1[j] = if (ix + 1 < w) ix + 1 else ix
            cwx[j] = fx - ix
        }
        val data = frame.data
        val stride = frame.rowStride
        val k = 1f / 255f
        var o = 0
        for (i in 0 until n) {
            var fy = tile.y + (i + 0.5f) * inv - 0.5f
            if (fy < 0f) fy = 0f else if (fy > maxY) fy = maxY
            val iy = fy.toInt()
            val wy = fy - iy
            val r0 = iy * stride
            val r1 = (if (iy + 1 < h) iy + 1 else iy) * stride
            for (j in 0 until n) {
                val a = cx0[j]
                val b = cx1[j]
                val t = cwx[j]
                val p00 = (data[r0 + a].toInt() and 0xFF).toFloat()
                val p01 = (data[r0 + b].toInt() and 0xFF).toFloat()
                val p10 = (data[r1 + a].toInt() and 0xFF).toFloat()
                val p11 = (data[r1 + b].toInt() and 0xFF).toFloat()
                val top = p00 + (p01 - p00) * t
                val bottom = p10 + (p11 - p10) * t
                out[o++] = (top + (bottom - top) * wy) * k
            }
        }
    }
}
