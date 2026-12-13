package com.braillevision.core.reading

import com.braillevision.core.model.DetectedCell
import org.junit.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull

class GuidanceAdvisorTest {

    private val good = listOf(cell(300f, 300f, height = 30f), cell(340f, 300f, height = 30f))

    private fun obs(t: Long, cells: List<DetectedCell>?, luma: Float = 120f) =
        FrameObservation(t, 640, 480, luma, cells, null)

    @Test
    fun nothingToSayForAGoodFrame() {
        assertNull(GuidanceAdvisor().advise(obs(0, good)))
    }

    @Test
    fun tooDarkComesFirst() {
        val a = GuidanceAdvisor()
        val tiny = listOf(cell(5f, 300f, width = 8f, height = 8f)) // also cut off and too small
        assertEquals(GuidanceAdvisor.TOO_DARK, a.advise(obs(0, tiny, luma = 20f)))
    }

    @Test
    fun noBrailleAfterTheWait() {
        val a = GuidanceAdvisor()
        assertNull(a.advise(obs(0, emptyList())))
        assertNull(a.advise(obs(2400, emptyList())))
        assertEquals(GuidanceAdvisor.NO_BRAILLE, a.advise(obs(2500, emptyList())))
    }

    @Test
    fun framesWithoutDetectionDoNotCountAsNoBraille() {
        val a = GuidanceAdvisor()
        a.advise(obs(0, good))
        assertNull(a.advise(obs(10_000, null)))
        // Seeing cells restarts the wait.
        a.advise(obs(10_100, good))
        assertNull(a.advise(obs(12_000, emptyList())))
        assertEquals(GuidanceAdvisor.NO_BRAILLE, a.advise(obs(12_600, emptyList())))
    }

    @Test
    fun cutOffOnOneSide() {
        // 2% of 640 = 12.8 px. A box from 2 to 22 touches the left edge.
        assertEquals(GuidanceAdvisor.CUT_LEFT, GuidanceAdvisor().advise(obs(0, good + cell(12f, 300f))))
        assertEquals(GuidanceAdvisor.CUT_RIGHT, GuidanceAdvisor().advise(obs(0, good + cell(630f, 300f))))
        assertEquals(GuidanceAdvisor.CUT_TOP, GuidanceAdvisor().advise(obs(0, good + cell(300f, 15f))))
        assertEquals(GuidanceAdvisor.CUT_BOTTOM, GuidanceAdvisor().advise(obs(0, good + cell(300f, 470f))))
    }

    @Test
    fun cutOffOnTwoSidesFallsThroughToSize() {
        val both = listOf(cell(5f, 300f, width = 8f, height = 8f), cell(635f, 300f, width = 8f, height = 8f))
        assertEquals(GuidanceAdvisor.TOO_SMALL, GuidanceAdvisor().advise(obs(0, both)))
    }

    @Test
    fun cutOffBeatsSize() {
        val cells = listOf(cell(300f, 300f, height = 10f), cell(10f, 300f, height = 10f))
        assertEquals(GuidanceAdvisor.CUT_LEFT, GuidanceAdvisor().advise(obs(0, cells)))
    }

    @Test
    fun tooSmallAndTooBigUseTheMedian() {
        val small = listOf(cell(300f, 300f, height = 10f), cell(340f, 300f, height = 12f), cell(380f, 300f, height = 40f))
        assertEquals(GuidanceAdvisor.TOO_SMALL, GuidanceAdvisor().advise(obs(0, small)))
        val big = listOf(cell(300f, 240f, width = 60f, height = 100f), cell(380f, 240f, width = 60f, height = 95f))
        assertEquals(GuidanceAdvisor.TOO_BIG, GuidanceAdvisor().advise(obs(0, big)))
    }

    @Test
    fun sameHintAtMostOncePerRepeatWindow() {
        val a = GuidanceAdvisor()
        assertEquals(GuidanceAdvisor.TOO_DARK, a.advise(obs(0, null, luma = 10f)))
        assertNull(a.advise(obs(1000, null, luma = 10f)))
        assertNull(a.advise(obs(4999, null, luma = 10f)))
        assertEquals(GuidanceAdvisor.TOO_DARK, a.advise(obs(5000, null, luma = 10f)))
    }

    @Test
    fun suppressedTopHintDoesNotFallThrough() {
        val a = GuidanceAdvisor()
        val tiny = listOf(cell(300f, 300f, width = 8f, height = 8f))
        assertEquals(GuidanceAdvisor.TOO_DARK, a.advise(obs(0, tiny, luma = 10f)))
        // Still dark: no "closer" hint in its place.
        assertNull(a.advise(obs(100, tiny, luma = 10f)))
        // Light fixed: the next problem is heard at once.
        assertEquals(GuidanceAdvisor.TOO_SMALL, a.advise(obs(200, tiny)))
    }

    @Test
    fun resetForgetsGivenHints() {
        val a = GuidanceAdvisor()
        a.advise(obs(0, null, luma = 10f))
        a.reset()
        assertEquals(GuidanceAdvisor.TOO_DARK, a.advise(obs(100, null, luma = 10f)))
    }
}
