package com.braillevision.core.vision

import org.junit.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith

class GrayFrameTest {
    // 3 wide, 2 tall:
    //  1 2 3
    //  4 5 6
    private fun small(): GrayFrame = GrayFrame(3, 2, byteArrayOf(1, 2, 3, 4, 5, 6))

    private fun GrayFrame.rows(): List<List<Int>> = (0 until height).map { y -> (0 until width).map { x -> this[x, y] } }

    @Test
    fun getIsUnsigned() {
        val f = GrayFrame(2, 1, byteArrayOf(0xFF.toByte(), 0x80.toByte()))
        assertEquals(255, f[0, 0])
        assertEquals(128, f[1, 0])
    }

    @Test
    fun rowStrideIsHonoured() {
        val f = GrayFrame(2, 2, byteArrayOf(1, 2, 99, 3, 4, 99), rowStride = 3)
        assertEquals(listOf(listOf(1, 2), listOf(3, 4)), f.rows())
        val r = f.rotated(0)
        assertEquals(2, r.rowStride)
        assertEquals(listOf(listOf(1, 2), listOf(3, 4)), r.rows())
    }

    @Test
    fun rotate90Clockwise() {
        val r = small().rotated(90)
        assertEquals(2, r.width)
        assertEquals(3, r.height)
        assertEquals(listOf(listOf(4, 1), listOf(5, 2), listOf(6, 3)), r.rows())
    }

    @Test
    fun rotate180() {
        val r = small().rotated(180)
        assertEquals(3, r.width)
        assertEquals(listOf(listOf(6, 5, 4), listOf(3, 2, 1)), r.rows())
    }

    @Test
    fun rotate270Clockwise() {
        val r = small().rotated(270)
        assertEquals(2, r.width)
        assertEquals(3, r.height)
        assertEquals(listOf(listOf(3, 6), listOf(2, 5), listOf(1, 4)), r.rows())
        assertEquals(r.rows(), small().rotated(-90).rows())
    }

    @Test
    fun rotationsCompose() {
        val f = small()
        assertEquals(f.rotated(180).rows(), f.rotated(90).rotated(90).rows())
        assertEquals(f.rows(), f.rotated(90).rotated(270).rows())
        assertEquals(f.rows(), f.rotated(360).rows())
    }

    @Test
    fun rotateWithPaddedStride() {
        val f = GrayFrame(3, 2, byteArrayOf(1, 2, 3, 0, 4, 5, 6, 0), rowStride = 4)
        assertEquals(listOf(listOf(4, 1), listOf(5, 2), listOf(6, 3)), f.rotated(90).rows())
    }

    @Test
    fun rotateRejectsOddAngles() {
        assertFailsWith<IllegalArgumentException> { small().rotated(45) }
    }

    @Test
    fun meanLuma() {
        assertEquals(3.5f, small().meanLuma(1), 1e-6f)
        // step 2 samples (0,0) and (2,0): (1 + 3) / 2
        assertEquals(2f, small().meanLuma(2), 1e-6f)
        val bright = GrayFrame(16, 16, ByteArray(256) { 200.toByte() })
        assertEquals(200f, bright.meanLuma(), 1e-6f)
    }
}
