package com.braillevision.app.ui

import org.junit.Assert.assertEquals
import org.junit.Test

class FitCenterTransformTest {

    @Test
    fun widerViewCentresHorizontally() {
        // 960 x 1280 portrait frame in a 1080 x 1000 view: height limits the scale.
        val t = FitCenterTransform.of(1080f, 1000f, 960, 1280)
        assertEquals(1000f / 1280f, t.scale, 1e-6f)
        assertEquals((1080f - 960f * t.scale) / 2f, t.offsetX, 1e-3f)
        assertEquals(0f, t.offsetY, 1e-3f)
        assertEquals(t.offsetX, t.x(0f), 1e-3f)
        assertEquals(1000f, t.y(1280f), 1e-3f)
    }

    @Test
    fun tallerViewCentresVertically() {
        val t = FitCenterTransform.of(480f, 2000f, 960, 1280)
        assertEquals(0.5f, t.scale, 1e-6f)
        assertEquals(0f, t.offsetX, 1e-3f)
        assertEquals((2000f - 640f) / 2f, t.offsetY, 1e-3f)
        assertEquals(240f, t.x(480f), 1e-3f)
    }

    @Test
    fun emptyFrameGivesZeroScale() {
        val t = FitCenterTransform.of(100f, 100f, 0, 0)
        assertEquals(0f, t.scale, 0f)
    }
}
