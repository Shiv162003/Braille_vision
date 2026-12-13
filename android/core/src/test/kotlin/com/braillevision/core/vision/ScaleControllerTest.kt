package com.braillevision.core.vision

import com.braillevision.core.model.DetectedCell
import com.braillevision.core.model.DotPattern
import org.junit.Test
import kotlin.test.assertEquals

class ScaleControllerTest {
    private fun cells(vararg heights: Float) = heights.map {
        DetectedCell(0f, 0f, it * 0.7f, it, DotPattern.EMPTY, 1f, List(6) { 0f })
    }

    @Test
    fun needsFiveCells() {
        val sc = ScaleController()
        assertEquals(1f, sc.update(cells(10f, 10f, 10f, 10f)))
        assertEquals(1f, sc.scale)
    }

    @Test
    fun movesToTargetWhenCloseEnough() {
        val sc = ScaleController()
        // median 28.333 -> desired 1.2
        assertEquals(34f / 28.333f, sc.update(cells(28.333f, 28.333f, 28.333f, 10f, 90f)), 1e-3f)
    }

    @Test
    fun dampedToOneAndAHalfPerCall() {
        val sc = ScaleController()
        val tiny = cells(5f, 5f, 5f, 5f, 5f) // desired 6.8
        assertEquals(1.5f, sc.update(tiny), 1e-5f)
        assertEquals(2.0f, sc.update(tiny), 1e-5f) // 2.25 clamped to max
        assertEquals(2.0f, sc.update(tiny), 1e-5f)
        sc.reset()
        assertEquals(1f, sc.scale)
        val huge = cells(200f, 200f, 200f, 200f, 200f) // desired 0.17
        assertEquals(1f / 1.5f, sc.update(huge), 1e-5f)
        assertEquals(1f / 2.25f, sc.update(huge), 1e-5f)
        assertEquals(0.3f, sc.update(huge), 1e-5f) // clamped to min
    }

    @Test
    fun usesCurrentScaleOnlyForDamping() {
        // Heights are in frame pixels, so the desired scale does not depend on the current one.
        val sc = ScaleController(initialScale = 1.6f)
        assertEquals(34f / 25f, sc.update(cells(25f, 25f, 25f, 25f, 25f)), 1e-5f)
    }

    @Test
    fun evenCountMedianAndInitialClamp() {
        val clamped = ScaleController(initialScale = 5f)
        assertEquals(2f, clamped.scale)
        val sc = ScaleController()
        // median of 20, 30, 30, 40, 50, 60 = 35 -> desired 0.971
        assertEquals(34f / 35f, sc.update(cells(60f, 20f, 30f, 50f, 40f, 30f)), 1e-4f)
    }
}
