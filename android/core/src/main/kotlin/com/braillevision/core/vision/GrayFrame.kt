package com.braillevision.core.vision

/**
 * An 8-bit luminance image, for example the Y plane of a CameraX `YUV_420_888` frame.
 *
 * Pixel (x, y) is stored at `data[y * rowStride + x]` as an unsigned byte. [rowStride] may be larger
 * than [width] when rows are padded, as camera buffers often are.
 *
 * @property width image width in pixels, at least 1.
 * @property height image height in pixels, at least 1.
 * @property data pixel bytes, at least `(height - 1) * rowStride + width` of them.
 * @property rowStride bytes from the start of one row to the start of the next.
 */
class GrayFrame(val width: Int, val height: Int, val data: ByteArray, val rowStride: Int = width) {
    init {
        require(width > 0 && height > 0) { "Frame size must be positive, got ${width}x$height" }
        require(rowStride >= width) { "rowStride ($rowStride) must be >= width ($width)" }
        require(data.size >= (height - 1) * rowStride + width) {
            "data has ${data.size} bytes, needs ${(height - 1) * rowStride + width}"
        }
    }

    /** Luminance at (x, y) as an unsigned value 0..255. No bounds check beyond the array's own. */
    operator fun get(x: Int, y: Int): Int = data[y * rowStride + x].toInt() and 0xFF

    /**
     * This frame rotated clockwise by [degrees] (0, 90, 180 or 270; any multiple of 90, negative values
     * allowed, e.g. -90 == 270). Always returns a new packed copy (`rowStride == width`), even for 0.
     *
     * For 90 degrees the output is `height` wide and `width` tall, and output pixel (x, y) is input pixel
     * (y, height - 1 - x): the input's top-left corner ends up at the output's top-right.
     */
    fun rotated(degrees: Int): GrayFrame {
        require(degrees % 90 == 0) { "Rotation must be a multiple of 90 degrees, got $degrees" }
        val d = ((degrees % 360) + 360) % 360
        val w = width
        val h = height
        val src = data
        val rs = rowStride
        return when (d) {
            0 -> {
                val out = ByteArray(w * h)
                for (y in 0 until h) System.arraycopy(src, y * rs, out, y * w, w)
                GrayFrame(w, h, out, w)
            }
            90 -> {
                // Output is h wide, w tall. out(x, y) = in(y, h - 1 - x).
                val out = ByteArray(w * h)
                for (iy in 0 until h) {
                    val ox = h - 1 - iy
                    val rowStart = iy * rs
                    for (ix in 0 until w) out[ix * h + ox] = src[rowStart + ix]
                }
                GrayFrame(h, w, out, h)
            }
            180 -> {
                // out(x, y) = in(w - 1 - x, h - 1 - y).
                val out = ByteArray(w * h)
                for (iy in 0 until h) {
                    val rowStart = iy * rs
                    val outRow = (h - 1 - iy) * w
                    for (ix in 0 until w) out[outRow + (w - 1 - ix)] = src[rowStart + ix]
                }
                GrayFrame(w, h, out, w)
            }
            else -> {
                // 270 clockwise. Output is h wide, w tall. out(x, y) = in(w - 1 - y, x).
                val out = ByteArray(w * h)
                for (iy in 0 until h) {
                    val rowStart = iy * rs
                    for (ix in 0 until w) out[(w - 1 - ix) * h + iy] = src[rowStart + ix]
                }
                GrayFrame(h, w, out, h)
            }
        }
    }

    /**
     * Average brightness 0..255, sampling every [step]-th pixel in both directions starting at (0, 0).
     * `step = 1` averages every pixel.
     */
    fun meanLuma(step: Int = 8): Float {
        require(step >= 1) { "step must be >= 1, got $step" }
        var sum = 0L
        var count = 0L
        var y = 0
        while (y < height) {
            val rowStart = y * rowStride
            var x = 0
            while (x < width) {
                sum += data[rowStart + x].toInt() and 0xFF
                count++
                x += step
            }
            y += step
        }
        return (sum.toDouble() / count).toFloat()
    }
}
