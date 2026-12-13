package com.braillevision.core.reading

import com.braillevision.core.model.DotPattern
import com.braillevision.core.model.Point
import org.junit.Test
import kotlin.test.assertEquals
import kotlin.test.assertNotNull
import kotlin.test.assertNull
import kotlin.test.assertTrue

class PageMapTest {

    private fun row(y: Float, n: Int, x0: Float = 100f, pitch: Float = 40f, dx: Float = 0f, dy: Float = 0f) =
        (0 until n).map { cell(x0 + it * pitch + dx, y + dy) }

    @Test
    fun matchesDetectionsAndKeepsIds() {
        val map = PageMap()
        val first = map.update(row(100f, 3), 0)
        assertEquals(MapUpdate(0, 3, null), first)
        val ids = map.allCells().map { it.id }

        val second = map.update(row(100f, 3, dx = 2f), 100)
        assertEquals(3, second.matched)
        assertEquals(0, second.added)
        assertEquals(ids, map.allCells().map { it.id })
        assertEquals(3, map.stableCells().size)
        // Running average of 100 and 102.
        assertEquals(101f, map.stableCells().first().cell.cx, 0.001f)
        assertEquals(2, map.stableCells().first().observations)
        assertEquals(100L, map.stableCells().first().lastSeenMs)
    }

    @Test
    fun matchingIsOneToOne() {
        val map = PageMap()
        map.update(listOf(cell(100f, 100f)), 0)
        // Two detections near the same mapped cell: the more confident one matches, the other is new.
        val u = map.update(listOf(cell(103f, 100f, confidence = 0.5f), cell(101f, 100f, confidence = 0.95f)), 10)
        assertEquals(1, u.matched)
        assertEquals(1, u.added)
        val stable = map.stableCells().single()
        assertEquals(100.5f, stable.cell.cx, 0.001f)
    }

    @Test
    fun farDetectionIsNotMatched() {
        val map = PageMap()
        map.update(listOf(cell(100f, 100f)), 0)
        // 0.5 * width 20 = 10 px; 11 px away is a different cell.
        val u = map.update(listOf(cell(111f, 100f)), 10)
        assertEquals(0, u.matched)
        assertEquals(1, u.added)
        assertEquals(2, map.size)
    }

    @Test
    fun votingFlipsAWrongDot() {
        val map = PageMap()
        val probsWrong = listOf(0.9f, 0.1f, 0.1f, 0.7f, 0.1f, 0.1f) // dot 4 read as raised once
        val probsRight = listOf(0.9f, 0.1f, 0.1f, 0.2f, 0.1f, 0.1f)
        map.update(listOf(cell(100f, 100f, DotPattern.parse("14"), probs = probsWrong)), 0)
        assertEquals(DotPattern.parse("14"), map.allCells().single().cell.pattern)

        map.update(listOf(cell(100f, 100f, DotPattern.parse("1"), probs = probsRight)), 100)
        map.update(listOf(cell(100f, 100f, DotPattern.parse("1"), probs = probsRight)), 200)
        val mapped = map.stableCells().single()
        assertEquals(DotPattern.parse("1"), mapped.cell.pattern)
        assertEquals((0.7f + 0.2f + 0.2f) / 3f, mapped.cell.dotProbabilities[3], 0.001f)
    }

    @Test
    fun occluderHidesButNeverDeletes() {
        val map = PageMap()
        map.update(listOf(cell(100f, 100f), cell(300f, 100f)), 0)
        val finger = Point(100f, 110f)

        // A detection under the finger is ignored (not matched, not added).
        val u = map.update(listOf(cell(102f, 100f)), 100, finger, 40f)
        assertEquals(0, u.matched)
        assertEquals(0, u.added)

        // Long after: the once-seen cell under the finger stays; the one in the open is pruned.
        map.update(emptyList(), 5000, finger, 40f)
        assertEquals(listOf(100f), map.allCells().map { it.cell.cx })
    }

    @Test
    fun driftShiftsTheWholeMap() {
        val map = PageMap()
        val cells = row(100f, 3) + row(150f, 3)
        map.update(cells, 0)
        map.update(cells, 100)
        val before = map.stableCells().associate { it.id to it.cell.cx }

        // The page moved 12 px right: more than matchFactor * width (10 px), so only drift correction saves it.
        val moved = row(100f, 3, dx = 12f) + row(150f, 3, dx = 12f)
        val u = map.update(moved, 200)
        val shift = assertNotNull(u.shift)
        assertEquals(12f, shift.x, 0.001f)
        assertEquals(0f, shift.y, 0.001f)
        assertEquals(6, u.matched)
        assertEquals(0, u.added)
        for (c in map.stableCells()) assertEquals(before.getValue(c.id) + 12f, c.cell.cx, 0.001f)
    }

    @Test
    fun noDriftCorrectionWhenDisabledOrSmall() {
        val cells = row(100f, 3) + row(150f, 3)
        val off = PageMap(driftCorrection = false)
        off.update(cells, 0)
        val u = off.update(row(100f, 3, dx = 12f) + row(150f, 3, dx = 12f), 100)
        assertNull(u.shift)
        assertEquals(6, u.added)

        val on = PageMap()
        on.update(cells, 0)
        // 3 px is under 0.25 * width (5 px): no shift, plain averaging.
        val small = on.update(row(100f, 3, dx = 3f) + row(150f, 3, dx = 3f), 100)
        assertNull(small.shift)
        assertEquals(6, small.matched)
    }

    @Test
    fun driftNeedsFiveMatches() {
        val map = PageMap()
        map.update(row(100f, 4), 0)
        val u = map.update(row(100f, 4, dx = 12f), 100)
        assertNull(u.shift)
        assertEquals(4, u.added)
    }

    @Test
    fun prunesOnceSeenCellsAfterThreeSeconds() {
        val map = PageMap()
        map.update(listOf(cell(100f, 100f), cell(300f, 100f)), 0)
        map.update(listOf(cell(100f, 100f)), 100) // the first cell is now stable
        map.update(emptyList(), 3000)
        assertEquals(2, map.size) // 3000 ms is not yet "more than 3000 ms"
        map.update(emptyList(), 3001)
        assertEquals(1, map.size)
        assertEquals(100f, map.allCells().single().cell.cx)
        // Stable cells are kept however long they are not seen.
        map.update(emptyList(), 60_000)
        assertEquals(1, map.size)
    }

    @Test
    fun cellAtUsesSlackAndOnlyStableCells() {
        val map = PageMap()
        map.update(listOf(cell(100f, 100f)), 0)
        assertNull(map.cellAt(Point(100f, 100f)), "a cell seen once is not stable yet")
        map.update(listOf(cell(100f, 100f)), 100)

        // Box x 90..110, y 85..115; slack 0.35 * 20 = 7 px across, 0.35 * 30 = 10.5 px down.
        assertNotNull(map.cellAt(Point(100f, 100f)))
        assertNotNull(map.cellAt(Point(116.9f, 100f)))
        assertNull(map.cellAt(Point(117.1f, 100f)))
        assertNotNull(map.cellAt(Point(100f, 125f)))
        assertNull(map.cellAt(Point(100f, 126f)))
        assertNull(map.cellAt(Point(112f, 100f), slackFactor = 0f))
    }

    @Test
    fun cellAtPicksTheNearestCentre() {
        val map = PageMap()
        val cells = listOf(cell(100f, 100f), cell(125f, 100f))
        map.update(cells, 0)
        map.update(cells, 100)
        // Both slack boxes contain x = 114; the right cell's centre is nearer.
        assertEquals(125f, map.cellAt(Point(114f, 100f))!!.cell.cx)
        assertEquals(100f, map.cellAt(Point(111f, 100f))!!.cell.cx)
    }

    @Test
    fun linesComeFromStableCells() {
        val map = PageMap()
        val cells = row(100f, 3, pitch = 30f) + row(160f, 3, pitch = 30f)
        map.update(cells + cell(600f, 400f), 0)
        map.update(cells, 100)
        val lines = map.lines()
        assertEquals(2, lines.size)
        assertTrue(lines.all { it.cells.size == 3 })
    }

    @Test
    fun clearEmptiesAndIdsKeepCounting() {
        val map = PageMap()
        map.update(listOf(cell(100f, 100f)), 0)
        val oldId = map.allCells().single().id
        map.clear()
        assertEquals(0, map.size)
        map.update(listOf(cell(100f, 100f)), 100)
        assertTrue(map.allCells().single().id > oldId)
    }
}
