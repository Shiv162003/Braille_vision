package com.braillevision.core.vision

import com.braillevision.core.model.DetectedCell
import com.braillevision.core.model.DotPattern
import org.junit.Test
import kotlin.test.assertEquals
import kotlin.test.assertSame

class CellMergerTest {
    private fun cell(x: Float, y: Float, conf: Float, w: Float = 20f) =
        DetectedCell(x, y, w, 30f, DotPattern.EMPTY, conf, List(6) { 0f })

    @Test
    fun keepsHigherConfidenceDuplicate() {
        val a = cell(100f, 100f, 0.6f)
        val b = cell(105f, 100f, 0.9f) // 5 < 0.5 * 20
        val out = CellMerger().merge(listOf(a, b))
        assertEquals(1, out.size)
        assertSame(b, out[0])
    }

    @Test
    fun distantCellsAreKeptAndSorted() {
        val a = cell(100f, 100f, 0.5f)
        val b = cell(111f, 100f, 0.7f) // 11 >= 10
        val c = cell(300f, 300f, 0.9f)
        assertEquals(listOf(c, b, a), CellMerger().merge(listOf(a, b, c)))
    }

    @Test
    fun usesSmallerWidth() {
        val big = cell(100f, 100f, 0.9f, w = 40f)
        val small = cell(108f, 100f, 0.8f, w = 10f) // 8 >= 0.5 * 10
        assertEquals(2, CellMerger().merge(listOf(big, small)).size)
        assertEquals(1, CellMerger(distanceFactor = 1f).merge(listOf(big, small)).size)
    }

    @Test
    fun equalConfidenceKeepsFirst() {
        val a = cell(100f, 100f, 0.8f)
        val b = cell(101f, 100f, 0.8f)
        assertSame(a, CellMerger().merge(listOf(a, b)).single())
    }

    @Test
    fun emptyAndSingle() {
        assertEquals(emptyList(), CellMerger().merge(emptyList()))
        val a = cell(1f, 1f, 0.5f)
        assertEquals(listOf(a), CellMerger().merge(listOf(a)))
    }
}
