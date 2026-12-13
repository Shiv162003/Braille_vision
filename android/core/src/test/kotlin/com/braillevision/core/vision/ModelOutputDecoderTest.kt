package com.braillevision.core.vision

import com.braillevision.core.model.DotPattern
import org.junit.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class ModelOutputDecoderTest {
    private val s = ModelSpec.OUTPUT_SIZE
    private val c = ModelSpec.CHANNELS
    private val unitTile = Tile(0f, 0f, 320f)

    private fun empty() = FloatArray(s * s * c)
    private fun FloatArray.set(i: Int, j: Int, ch: Int, v: Float) { this[(i * s + j) * c + ch] = v }

    @Test
    fun emptyOutputGivesNoCells() {
        assertTrue(ModelOutputDecoder().decode(empty(), unitTile).isEmpty())
    }

    @Test
    fun singlePeakWithDotsAndSize() {
        val out = empty()
        out.set(10, 20, 0, 0.9f)
        out.set(10, 20, 1, 0.8f) // dot 1
        out.set(10, 20, 2, 0.5f) // dot 2, exactly at threshold
        out.set(10, 20, 3, 0.49f)
        out.set(10, 20, 5, 0.7f) // dot 5
        out.set(10, 20, 7, 0.375f) // width 24
        out.set(10, 20, 8, 0.5f) // height 32
        val cells = ModelOutputDecoder().decode(out, unitTile)
        assertEquals(1, cells.size)
        val cell = cells[0]
        assertEquals((20 + 0.5f) * 4, cell.cx, 1e-5f)
        assertEquals((10 + 0.5f) * 4, cell.cy, 1e-5f)
        assertEquals(24f, cell.width, 1e-5f)
        assertEquals(32f, cell.height, 1e-5f)
        assertEquals(DotPattern.of(1, 2, 5), cell.pattern)
        assertEquals(0.9f, cell.confidence)
        assertEquals(listOf(0.8f, 0.5f, 0.49f, 0f, 0.7f, 0f), cell.dotProbabilities)
    }

    @Test
    fun subPixelOffsetIsWeightedMean() {
        val out = empty()
        out.set(30, 40, 0, 1.0f)
        out.set(30, 41, 0, 0.5f)  // right
        out.set(29, 40, 0, 0.25f) // above
        val cell = ModelOutputDecoder().decode(out, unitTile).single()
        val sum = 1.75f
        assertEquals((40 + 0.5f + 0.5f / sum) * 4, cell.cx, 1e-4f)
        assertEquals((30 + 0.5f - 0.25f / sum) * 4, cell.cy, 1e-4f)
    }

    @Test
    fun subPixelAtBorderUsesInBoundsWindow() {
        val out = empty()
        out.set(0, 0, 0, 0.8f)
        out.set(0, 1, 0, 0.2f)
        out.set(1, 1, 0, 0.2f)
        val cell = ModelOutputDecoder().decode(out, unitTile).single()
        assertEquals((0.5f + 0.4f / 1.2f) * 4, cell.cx, 1e-4f)
        assertEquals((0.5f + 0.2f / 1.2f) * 4, cell.cy, 1e-4f)
    }

    @Test
    fun thresholdIsInclusive() {
        val out = empty()
        out.set(5, 5, 0, 0.35f)
        out.set(50, 50, 0, 0.3499f)
        val cells = ModelOutputDecoder().decode(out, unitTile)
        assertEquals(1, cells.size)
        assertEquals(22f, cells[0].cx, 1e-4f)
        assertEquals(2, ModelOutputDecoder(centerThreshold = 0.3f).decode(out, unitTile).size)
    }

    @Test
    fun plateauKeepsFirstInRowMajorOrder() {
        val out = empty()
        // 2 x 2 plateau at rows 10..11, cols 10..11
        for (i in 10..11) for (j in 10..11) out.set(i, j, 0, 0.7f)
        val cell = ModelOutputDecoder().decode(out, unitTile).single()
        // peak (10,10); window has 4 equal weights at dx, dy in {0, +1}: offset 0.5 each
        assertEquals((10 + 0.5f + 0.5f) * 4, cell.cx, 1e-4f)
        assertEquals((10 + 0.5f + 0.5f) * 4, cell.cy, 1e-4f)
    }

    @Test
    fun horizontalTieKeepsLeft() {
        val out = empty()
        out.set(20, 20, 0, 0.6f)
        out.set(20, 21, 0, 0.6f)
        val cells = ModelOutputDecoder().decode(out, unitTile)
        assertEquals(1, cells.size)
        assertEquals((20 + 0.5f + 0.5f) * 4, cells[0].cx, 1e-4f)
    }

    @Test
    fun lowerNeighbourIsNotAPeak() {
        val out = empty()
        out.set(20, 20, 0, 0.9f)
        out.set(21, 21, 0, 0.8f)
        out.set(22, 22, 0, 0.85f) // not adjacent to (20,20): a separate peak? neighbours (21,21)=0.8 -> yes
        val cells = ModelOutputDecoder().decode(out, unitTile)
        assertEquals(2, cells.size)
        assertEquals(0.9f, cells[0].confidence)
        assertEquals(0.85f, cells[1].confidence)
    }

    @Test
    fun mapsThroughTileWithScale() {
        val out = empty()
        out.set(10, 20, 0, 1f)
        out.set(10, 20, 7, 0.5f)
        out.set(10, 20, 8, 0.25f)
        val tile = Tile(100f, 50f, 640f) // scale 0.5
        val cell = ModelOutputDecoder().decode(out, tile).single()
        assertEquals(100f + 82f * 2, cell.cx, 1e-4f)
        assertEquals(50f + 42f * 2, cell.cy, 1e-4f)
        assertEquals(64f, cell.width, 1e-4f)
        assertEquals(32f, cell.height, 1e-4f)

        val zoomed = ModelOutputDecoder().decode(out, Tile(10f, 20f, 160f)).single() // scale 2
        assertEquals(10f + 82f / 2, zoomed.cx, 1e-4f)
        assertEquals(20f + 42f / 2, zoomed.cy, 1e-4f)
        assertEquals(16f, zoomed.width, 1e-4f)
    }

    @Test
    fun customDotThreshold() {
        val out = empty()
        out.set(1, 1, 0, 1f)
        out.set(1, 1, 6, 0.3f)
        assertEquals(DotPattern.EMPTY, ModelOutputDecoder().decode(out, unitTile).single().pattern)
        assertEquals(DotPattern.of(6), ModelOutputDecoder(dotThreshold = 0.25f).decode(out, unitTile).single().pattern)
    }

    @Test
    fun gaussianBlobsDecodeToTheirCentres() {
        val out = empty()
        val centres = listOf(12.3f to 40.7f, 60.5f to 10.2f, 70.9f to 70.1f) // (x, y) in output px
        for ((x0, y0) in centres) {
            for (i in 0 until s) for (j in 0 until s) {
                val dx = j + 0.5f - x0
                val dy = i + 0.5f - y0
                val v = kotlin.math.exp(-(dx * dx + dy * dy) / (2 * 0.8f * 0.8f))
                val idx = (i * s + j) * c
                if (v > out[idx]) out[idx] = v
            }
        }
        val cells = ModelOutputDecoder().decode(out, unitTile).sortedBy { it.cy }
        assertEquals(3, cells.size)
        val expected = centres.sortedBy { it.second }
        for (k in 0 until 3) {
            assertEquals(expected[k].first * 4, cells[k].cx, 1.6f)
            assertEquals(expected[k].second * 4, cells[k].cy, 1.6f)
        }
    }
}
