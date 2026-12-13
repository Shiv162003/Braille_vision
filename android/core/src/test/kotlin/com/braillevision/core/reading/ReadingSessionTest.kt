package com.braillevision.core.reading

import com.braillevision.core.model.DetectedCell
import com.braillevision.core.model.DotPattern
import com.braillevision.core.model.Point
import org.junit.Test
import kotlin.test.assertEquals
import kotlin.test.assertNull
import kotlin.test.assertTrue

class ReadingSessionTest {

    private val a = DotPattern.parse("1")
    private val b = DotPattern.parse("12")
    private val c = DotPattern.parse("14")
    private val d = DotPattern.parse("145")
    private val e = DotPattern.parse("15")
    private val f = DotPattern.parse("124")

    /** Two lines: "abc" at y = 100 and "def" at y = 200, cells 30 px apart. */
    private val page: List<DetectedCell> = listOf(
        cell(100f, 100f, a), cell(130f, 100f, b), cell(160f, 100f, c),
        cell(100f, 200f, d), cell(130f, 200f, e), cell(160f, 200f, f),
    )

    private val onA = Point(100f, 100f)
    private val onB = Point(130f, 100f)
    private val onD = Point(100f, 200f)
    private val offCells = Point(400f, 400f)

    private fun obs(t: Long, cells: List<DetectedCell>? = null, finger: Point? = null, luma: Float = 120f) =
        FrameObservation(t, 640, 480, luma, cells, finger)

    private fun readySession(): ReadingSession {
        val s = ReadingSession(FakeTable())
        s.onFrame(obs(0, page))
        s.onFrame(obs(100, page))
        return s
    }

    private fun List<ReaderEvent>.speaks() = filterIsInstance<ReaderEvent.Speak>().map { it.text }
    private fun List<ReaderEvent>.haptics() = filterIsInstance<ReaderEvent.Haptic>().map { it.kind }
    private fun List<ReaderEvent>.fingerEvents() = filterIsInstance<ReaderEvent.FingerOnCell>()

    @Test
    fun pageReadyFiresOnce() {
        val s = ReadingSession(FakeTable())
        assertTrue(s.onFrame(obs(0, page)).isEmpty())
        val ready = s.onFrame(obs(100, page))
        assertEquals(
            listOf(
                ReaderEvent.PageReady(6, 2),
                ReaderEvent.Speak("Page ready. 2 lines found. Put your finger on the Braille.", interrupt = true),
                ReaderEvent.Haptic(HapticKind.PAGE_READY),
            ),
            ready,
        )
        assertTrue(s.onFrame(obs(200, page)).isEmpty())
        assertTrue(s.onFrame(obs(300, page + cell(300f, 300f))).none { it is ReaderEvent.PageReady })
    }

    @Test
    fun dwellDebouncesTheAnnouncement() {
        val s = readySession()
        assertTrue(s.onFrame(obs(1000, finger = onA)).isEmpty())
        assertTrue(s.onFrame(obs(1100, finger = onA)).isEmpty())
        val events = s.onFrame(obs(1250, finger = onA))
        val finger = events.fingerEvents().single()
        assertEquals(100f, finger.cell!!.cell.cx)
        assertEquals(0, finger.lineIndex)
        assertEquals(0, finger.indexInLine)
        assertEquals("a", finger.meaning)
        assertEquals(listOf(ReaderEvent.Speak("a", interrupt = true)), events.filterIsInstance<ReaderEvent.Speak>())
        assertEquals(listOf(HapticKind.NEW_CELL), events.haptics())
        // Staying on the same cell says nothing more.
        assertTrue(s.onFrame(obs(1300, finger = onA)).isEmpty())
        assertTrue(s.onFrame(obs(2000, finger = onA)).isEmpty())
    }

    @Test
    fun newCellAndNewLineHaptics() {
        val s = readySession()
        s.onFrame(obs(1000, finger = onA))
        s.onFrame(obs(1250, finger = onA))

        s.onFrame(obs(1400, finger = onB))
        val toB = s.onFrame(obs(1650, finger = onB))
        assertEquals(listOf(HapticKind.NEW_CELL), toB.haptics())
        assertEquals(listOf("b"), toB.speaks())
        assertEquals(0 to 1, toB.fingerEvents().single().let { it.lineIndex to it.indexInLine })

        s.onFrame(obs(1700, finger = onD))
        val toD = s.onFrame(obs(1950, finger = onD))
        assertEquals(listOf(HapticKind.NEW_LINE), toD.haptics())
        assertEquals(listOf("d"), toD.speaks())
        assertEquals(1 to 0, toD.fingerEvents().single().let { it.lineIndex to it.indexInLine })
    }

    @Test
    fun briefVisitElsewhereDoesNotRepeatButARealMoveDoes() {
        val s = readySession()
        s.onFrame(obs(1000, finger = onA))
        s.onFrame(obs(1250, finger = onA))
        // A short slip onto b (under the dwell) and back to a: nothing new.
        s.onFrame(obs(1300, finger = onB))
        s.onFrame(obs(1400, finger = onA))
        assertTrue(s.onFrame(obs(1700, finger = onA)).speaks().isEmpty())
        // b announced, then back to a: a is announced again.
        s.onFrame(obs(1800, finger = onB))
        assertEquals(listOf("b"), s.onFrame(obs(2100, finger = onB)).speaks())
        s.onFrame(obs(2200, finger = onA))
        assertEquals(listOf("a"), s.onFrame(obs(2450, finger = onA)).speaks())
    }

    @Test
    fun noCellHapticOnce() {
        val s = readySession()
        assertTrue(s.onFrame(obs(1000, finger = offCells)).haptics().isEmpty())
        assertEquals(listOf(HapticKind.NO_CELL), s.onFrame(obs(1250, finger = offCells)).haptics())
        assertTrue(s.onFrame(obs(1500, finger = offCells)).haptics().isEmpty())
        assertTrue(s.onFrame(obs(3000, finger = offCells)).haptics().isEmpty())

        // After visiting a cell, leaving it again signals once more, and clears the finger highlight.
        s.onFrame(obs(3100, finger = onA))
        s.onFrame(obs(3400, finger = onA))
        s.onFrame(obs(3500, finger = offCells))
        val off = s.onFrame(obs(3750, finger = offCells))
        assertEquals(listOf(HapticKind.NO_CELL), off.haptics())
        assertEquals(listOf(ReaderEvent.FingerOnCell(null, -1, -1, null)), off.fingerEvents())
        // Resting off the cells counts as leaving: coming back to a announces it again.
        s.onFrame(obs(3800, finger = onA))
        assertEquals(listOf("a"), s.onFrame(obs(4100, finger = onA)).speaks())
    }

    @Test
    fun noCellNeedsAMap() {
        val s = ReadingSession(FakeTable())
        s.onFrame(obs(0, finger = offCells))
        assertTrue(s.onFrame(obs(500, finger = offCells)).haptics().isEmpty())
    }

    @Test
    fun hintsSuppressedWhileOnACell() {
        val s = readySession()
        // Too dark, but the finger is on a cell: no hint.
        assertTrue(s.onFrame(obs(1000, finger = onA, luma = 10f)).none { it is ReaderEvent.Hint })
        assertTrue(s.onFrame(obs(1250, finger = onA, luma = 10f)).none { it is ReaderEvent.Hint })
        // Off the cells: the hint is given.
        val off = s.onFrame(obs(1300, finger = offCells, luma = 10f))
        assertEquals(listOf(ReaderEvent.Hint(GuidanceAdvisor.TOO_DARK)), off.filterIsInstance<ReaderEvent.Hint>())
    }

    @Test
    fun readPageTranslatesLines() {
        val s = ReadingSession(FakeTable())
        assertEquals(ReaderEvent.Speak(ReadingSession.NOTHING_YET, interrupt = true), s.readPage())
        s.onFrame(obs(0, page))
        assertEquals(ReadingSession.NOTHING_YET, s.readPage().text, "cells seen once are not stable yet")
        s.onFrame(obs(100, page))
        assertEquals("abc. def", s.readPage().text)
    }

    @Test
    fun indexInLineCountsSpaces() {
        // "abc d": the gap before the 4th cell is a word space, so d is at index 4 of the line's patterns.
        val line = listOf(cell(100f, 100f, a), cell(130f, 100f, b), cell(160f, 100f, c), cell(280f, 100f, d))
        val s = ReadingSession(FakeTable(), pageReadyCells = 4)
        s.onFrame(obs(0, line))
        s.onFrame(obs(100, line))
        s.onFrame(obs(1000, finger = Point(280f, 100f)))
        val ev = s.onFrame(obs(1300, finger = Point(280f, 100f))).fingerEvents().single()
        assertEquals(0, ev.lineIndex)
        assertEquals(4, ev.indexInLine)
        assertEquals("d", ev.meaning)
        assertEquals("abc d", s.readPage().text)
    }

    @Test
    fun repeatLastAddsDotsAndSurvivesLift() {
        val s = readySession()
        assertNull(s.repeatLast())
        s.onFrame(obs(1000, finger = onB))
        s.onFrame(obs(1250, finger = onB))
        assertEquals(ReaderEvent.Speak("b, dots 1 and 2", interrupt = true), s.repeatLast())

        val lift = s.onFrame(obs(1300, finger = null))
        assertEquals(listOf(ReaderEvent.FingerOnCell(null, -1, -1, null)), lift.fingerEvents())
        assertEquals("b, dots 1 and 2", s.repeatLast()?.text)

        // Putting the finger back on the same cell announces it again, after the dwell.
        assertTrue(s.onFrame(obs(1400, finger = onB)).isEmpty())
        assertEquals(listOf("b"), s.onFrame(obs(1650, finger = onB)).speaks())
    }

    @Test
    fun liftResetsTheDwell() {
        val s = readySession()
        s.onFrame(obs(1000, finger = onA))
        s.onFrame(obs(1200, finger = null))
        s.onFrame(obs(1220, finger = onA))
        assertTrue(s.onFrame(obs(1300, finger = onA)).speaks().isEmpty())
        assertEquals(listOf("a"), s.onFrame(obs(1470, finger = onA)).speaks())
    }

    @Test
    fun resetClearsEverything() {
        val s = readySession()
        s.onFrame(obs(1000, finger = onA))
        s.onFrame(obs(1250, finger = onA))
        s.reset()
        assertEquals(0, s.pageMap.size)
        assertNull(s.repeatLast())
        assertEquals(ReadingSession.NOTHING_YET, s.readPage().text)
        s.onFrame(obs(2000, page))
        assertTrue(s.onFrame(obs(2100, page)).any { it is ReaderEvent.PageReady }, "page ready fires again")
        // The first cell after a reset is a new cell, not a new line.
        s.onFrame(obs(3000, finger = onD))
        assertEquals(listOf(HapticKind.NEW_CELL), s.onFrame(obs(3300, finger = onD)).haptics())
    }

    @Test
    fun readPageModeIsSilentForTheFinger() {
        val s = readySession()
        s.mode = ReadingMode.READ_PAGE
        for (t in 1000L..2000L step 100) {
            val ev = s.onFrame(obs(t, finger = onA))
            assertTrue(ev.none { it is ReaderEvent.Speak || it is ReaderEvent.Haptic || it is ReaderEvent.FingerOnCell })
        }
        for (t in 2100L..3000L step 100) assertTrue(s.onFrame(obs(t, finger = offCells)).haptics().isEmpty())
        assertEquals("abc. def", s.readPage().text)

        s.mode = ReadingMode.EXPLORE
        s.onFrame(obs(4000, finger = onA))
        assertEquals(listOf("a"), s.onFrame(obs(4250, finger = onA)).speaks())
    }

    @Test
    fun fingerOccludesDetectionsWhileMapping() {
        val s = ReadingSession(FakeTable())
        // The finger rests on a; detections near it (default radius 40 px with no stable cells) are ignored.
        s.onFrame(obs(0, page, finger = onA))
        assertEquals(4, s.pageMap.size) // a and b (30 px away) are hidden
        s.onFrame(obs(100, page))
        assertEquals(6, s.pageMap.size)
    }

    @Test
    fun tableCanBeChanged() {
        val s = readySession()
        s.table = object : com.braillevision.core.language.BrailleTable by FakeTable() {
            override fun translate(cells: List<DotPattern?>): String = "x".repeat(cells.size)
        }
        assertEquals("xxx. xxx", s.readPage().text)
    }
}
