package com.braillevision.core.vision

import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

/**
 * Checks the Kotlin decoder against the Python reference decoder (ml/braille_dots/decode.py)
 * on a real output of the trained model. The data comes from ml/scripts/export_tflite.py and
 * ml/scripts/make_kotlin_golden.py.
 */
class GoldenDecoderTest {

    private data class Expected(val cx: Float, val cy: Float, val w: Float, val h: Float, val bits: Int, val confidence: Float)

    private fun resource(name: String): ByteArray =
        requireNotNull(javaClass.getResourceAsStream("/golden/$name")) { "missing test resource $name" }.use { it.readBytes() }

    private fun output(): FloatArray {
        val bytes = resource("golden_output.f32")
        val out = FloatArray(ModelSpec.OUTPUT_SIZE * ModelSpec.OUTPUT_SIZE * ModelSpec.CHANNELS)
        assertEquals(out.size * 4, bytes.size, "golden output size")
        ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(out)
        return out
    }

    private fun expected(name: String): List<Expected> =
        String(resource(name)).lines().drop(1).filter { it.isNotBlank() }.map { line ->
            val p = line.split(",")
            Expected(p[0].toFloat(), p[1].toFloat(), p[2].toFloat(), p[3].toFloat(), p[4].toInt(), p[5].toFloat())
        }

    private fun check(tile: Tile, expectedFile: String) {
        val want = expected(expectedFile)
        val got = ModelOutputDecoder().decode(output(), tile)
        assertTrue(want.isNotEmpty(), "golden data has cells")
        assertEquals(want.size, got.size, "number of cells")
        for ((i, pair) in want.zip(got).withIndex()) {
            val (e, g) = pair
            assertTrue(abs(e.cx - g.cx) < 1e-2f && abs(e.cy - g.cy) < 1e-2f, "cell $i centre: want (${e.cx}, ${e.cy}) got (${g.cx}, ${g.cy})")
            assertTrue(abs(e.w - g.width) < 1e-2f && abs(e.h - g.height) < 1e-2f, "cell $i size")
            assertEquals(e.bits, g.pattern.bits, "cell $i dots")
            assertTrue(abs(e.confidence - g.confidence) < 1e-5f, "cell $i confidence")
        }
    }

    @Test
    fun matchesPythonDecoderOnIdentityTile() = check(Tile(0f, 0f, 320f), "cells_identity_tile.csv")

    @Test
    fun matchesPythonDecoderOnScaledTile() {
        val p = String(resource("example_tile.txt")).trim().split(",")
        check(Tile(p[0].toFloat(), p[1].toFloat(), p[2].toFloat(), p[3].toFloat().toInt()), "cells_example_tile.csv")
    }
}
