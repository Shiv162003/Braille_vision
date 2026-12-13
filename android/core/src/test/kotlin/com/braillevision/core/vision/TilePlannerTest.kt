package com.braillevision.core.vision

import com.braillevision.core.model.Box
import org.junit.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class TilePlannerTest {
    private val planner = TilePlanner()

    @Test
    fun frameSmallerThanTileGivesOneTileAtOrigin() {
        val tiles = planner.plan(200, 100, 1f)
        assertEquals(listOf(Tile(0f, 0f, 320f)), tiles)
    }

    @Test
    fun exactFitGivesOneTile() {
        assertEquals(listOf(Tile(0f, 0f, 320f)), planner.plan(320, 320, 1f))
        assertEquals(listOf(Tile(0f, 0f, 640f)), planner.plan(640, 640, 0.5f))
    }

    @Test
    fun overlappingTilesEndAtFrameEdge() {
        val tiles = planner.plan(1280, 960, 1f)
        val xs = tiles.map { it.x }.distinct()
        val ys = tiles.map { it.y }.distinct()
        // stride = 320 * 0.85 = 272
        assertEquals(listOf(0f, 272f, 544f, 816f, 960f), xs)
        assertEquals(listOf(0f, 272f, 544f, 640f), ys)
        assertEquals(20, tiles.size)
        // row-major
        assertEquals(Tile(272f, 0f, 320f), tiles[1])
        assertEquals(Tile(0f, 272f, 320f), tiles[5])
        for (t in tiles) {
            assertTrue(t.x >= 0f && t.x + t.sourceSize <= 1280f + 1e-3f)
            assertTrue(t.y >= 0f && t.y + t.sourceSize <= 960f + 1e-3f)
        }
    }

    @Test
    fun scaleSetsSourceSize() {
        val tiles = planner.plan(1280, 960, 2f)
        assertTrue(tiles.all { it.sourceSize == 160f && it.scale == 2f })
        assertEquals(1280f, tiles.maxOf { it.x + it.sourceSize }, 1e-3f)
    }

    @Test
    fun oneDimensionSmallerThanTile() {
        val tiles = planner.plan(700, 300, 1f)
        assertEquals(listOf(0f, 272f, 380f), tiles.map { it.x })
        assertTrue(tiles.all { it.y == 0f })
    }

    @Test
    fun roiIsCoveredAndClipped() {
        val tiles = planner.plan(1280, 960, 1f, Box(100f, 100f, 800f, 300f))
        assertEquals(listOf(100f, 372f, 480f), tiles.map { it.x }.distinct())
        // ROI is 200 tall, shorter than a tile: one row centred on it (200 - 160 = 40).
        assertEquals(listOf(40f), tiles.map { it.y }.distinct())

        val clipped = planner.plan(1280, 960, 1f, Box(-50f, 900f, 200f, 2000f))
        assertEquals(1, clipped.size)
        // centred on x 0..200 -> -60, clamped to 0; y 900..960 -> 770, clamped to 640
        assertEquals(Tile(0f, 640f, 320f), clipped[0])
    }

    @Test
    fun roiOutsideFrameGivesNothing() {
        assertTrue(planner.plan(640, 480, 1f, Box(700f, 0f, 800f, 100f)).isEmpty())
    }

    @Test
    fun noOverlapOption() {
        val tiles = TilePlanner(overlapFraction = 0f).plan(640, 320, 1f)
        assertEquals(listOf(0f, 320f), tiles.map { it.x })
    }
}
