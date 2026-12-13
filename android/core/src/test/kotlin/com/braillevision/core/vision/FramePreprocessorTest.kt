package com.braillevision.core.vision

import org.junit.Test
import kotlin.test.assertEquals

class FramePreprocessorTest {
    /** value = 2 * x + y (fits in 0..255 for small frames). */
    private fun gradient(w: Int, h: Int) = GrayFrame(w, h, ByteArray(w * h) { (2 * (it % w) + it / w).toByte() })

    @Test
    fun identityScaleCopiesPixels() {
        val f = gradient(10, 10)
        val out = FloatArray(4 * 4)
        FramePreprocessor().fill(f, Tile(3f, 2f, 4f, inputSize = 4), out)
        for (i in 0 until 4) for (j in 0 until 4) {
            assertEquals(f[3 + j, 2 + i] / 255f, out[i * 4 + j], 1e-6f)
        }
    }

    @Test
    fun bilinearOnLinearGradientIsExact() {
        // Upsample x2: sample positions fx = x + (j + 0.5) / 2 - 0.5 = x + j/2 - 0.25
        val f = gradient(20, 20)
        val n = 8
        val out = FloatArray(n * n)
        val tile = Tile(5f, 6f, 4f, inputSize = n)
        FramePreprocessor().fill(f, tile, out)
        for (i in 0 until n) for (j in 0 until n) {
            val fx = 5f + j / 2f - 0.25f
            val fy = 6f + i / 2f - 0.25f
            assertEquals((2 * fx + fy) / 255f, out[i * n + j], 1e-5f, "at $i,$j")
        }
    }

    @Test
    fun downsampleSamplesPixelCentres() {
        // scale 0.5: input pixel j samples fx = (j + 0.5) * 2 - 0.5 = 2j + 0.5
        val f = gradient(16, 16)
        val out = FloatArray(16)
        FramePreprocessor().fill(f, Tile(0f, 0f, 8f, inputSize = 4), out)
        for (i in 0 until 4) for (j in 0 until 4) {
            assertEquals((2 * (2 * j + 0.5f) + (2 * i + 0.5f)) / 255f, out[i * 4 + j], 1e-5f)
        }
    }

    @Test
    fun outsideSamplesClampToEdge() {
        val f = gradient(4, 4)
        val out = FloatArray(16)
        // Tile starts 2 pixels left of and above the frame and hangs past the right/bottom.
        FramePreprocessor().fill(f, Tile(-2f, -2f, 8f, inputSize = 4), out)
        // scale 0.5: fx = -2 + 2j + 0.5 -> -1.5, 0.5, 2.5, 4.5 -> clamp to 0, 0.5, 2.5, 3
        val xs = floatArrayOf(0f, 0.5f, 2.5f, 3f)
        for (i in 0 until 4) for (j in 0 until 4) {
            assertEquals((2 * xs[j] + xs[i]) / 255f, out[i * 4 + j], 1e-5f)
        }
    }

    @Test
    fun valuesAreUnsignedAndNormalised() {
        val f = GrayFrame(2, 2, ByteArray(4) { 0xFF.toByte() })
        val out = FloatArray(9)
        FramePreprocessor().fill(f, Tile(0f, 0f, 2f, inputSize = 3), out)
        out.forEach { assertEquals(1f, it, 1e-6f) }
    }

    @Test
    fun reusesBuffersAcrossInputSizes() {
        val p = FramePreprocessor()
        val f = gradient(10, 10)
        val a = FloatArray(4); p.fill(f, Tile(0f, 0f, 2f, 2), a)
        val b = FloatArray(9); p.fill(f, Tile(0f, 0f, 3f, 3), b)
        assertEquals(f[2, 2] / 255f, b[8], 1e-6f)
        val c = FloatArray(4); p.fill(f, Tile(0f, 0f, 2f, 2), c)
        assertEquals(a.toList(), c.toList())
    }
}
