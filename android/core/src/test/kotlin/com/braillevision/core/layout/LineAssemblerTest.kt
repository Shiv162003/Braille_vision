package com.braillevision.core.layout

import com.braillevision.core.model.DetectedCell
import com.braillevision.core.model.DotPattern
import org.junit.Test
import kotlin.math.cos
import kotlin.math.sin
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class LineAssemblerTest {
    private val pitch = 24f
    private val lineSpacing = 50f

    /** Builds a page from lines written as strings: '#' is a cell, ' ' an empty cell position. */
    private fun page(vararg lines: String, angleDeg: Float = 0f, ox: Float = 100f, oy: Float = 100f): List<DetectedCell> {
        val a = Math.toRadians(angleDeg.toDouble())
        val c = cos(a).toFloat()
        val s = sin(a).toFloat()
        val out = ArrayList<DetectedCell>()
        var id = 0
        lines.forEachIndexed { row, text ->
            text.forEachIndexed { col, ch ->
                if (ch != ' ') {
                    val x = col * pitch
                    val y = row * lineSpacing
                    // Tag each cell with a pattern so tests can check order: bits = id % 63 + 1.
                    out.add(
                        DetectedCell(
                            ox + c * x - s * y, oy + s * x + c * y, 17f, 26f,
                            DotPattern(id++ % 63 + 1), 0.9f, List(6) { 0f },
                        ),
                    )
                }
            }
        }
        return out
    }

    private fun BrailleLine.shape(): String = tokens.joinToString("") { if (it is LineToken.Space) " " else "#" }

    private fun BrailleLine.ids(): List<Int> = cells.map { it.pattern.bits - 1 }

    @Test
    fun emptyInput() {
        assertTrue(LineAssembler().assemble(emptyList()).isEmpty())
    }

    @Test
    fun threeLinesWithWordGaps() {
        val cells = page("### ##  ####", "#####", "## #").shuffled(java.util.Random(1))
        val lines = LineAssembler().assemble(cells)
        assertEquals(listOf("### ## ####", "#####", "## #"), lines.map { it.shape() })
        // Left to right, top to bottom: ids were assigned in that order.
        assertEquals((0 until 17).toList(), lines.flatMap { it.ids() })
    }

    @Test
    fun patternsHaveNullForSpaces() {
        val line = LineAssembler().assemble(page("# #")).single()
        assertEquals(3, line.patterns.size)
        assertEquals(null, line.patterns[1])
        assertEquals(2, line.cells.size)
    }

    @Test
    fun tiltedSixDegrees() {
        for (angle in listOf(6f, -6f, 8f)) {
            val cells = page(
                "#### ### ##### ## ######",
                "##",
                "###### #### ###",
                "# ##########",
                angleDeg = angle, ox = 300f, oy = 300f,
            ).shuffled(java.util.Random(7))
            val lines = LineAssembler().assemble(cells)
            assertEquals(
                listOf("#### ### ##### ## ######", "##", "###### #### ###", "# ##########"),
                lines.map { it.shape() },
                "angle $angle",
            )
        }
    }

    @Test
    fun singleCellLines() {
        val lines = LineAssembler().assemble(page("#", "", "#", "#"))
        assertEquals(3, lines.size)
        assertTrue(lines.all { it.shape() == "#" })
        assertEquals(listOf(0, 1, 2), lines.flatMap { it.ids() })
    }

    @Test
    fun twoCellLineUsesWidthForPitch() {
        // 1.4 * 17 = 23.8 pitch, word gap > 38.08: two positions apart (48) is a space, adjacent (24) is not.
        assertEquals("# #", LineAssembler().assemble(page("# #")).single().shape())
        assertEquals("##", LineAssembler().assemble(page("##")).single().shape())
    }

    @Test
    fun jitterDoesNotSplitLines() {
        val rnd = java.util.Random(3)
        val cells = page("############", "########").map {
            it.copy(cx = it.cx + (rnd.nextFloat() - 0.5f) * 3f, cy = it.cy + (rnd.nextFloat() - 0.5f) * 6f)
        }
        val lines = LineAssembler().assemble(cells)
        assertEquals(listOf("############", "########"), lines.map { it.shape() })
    }

    @Test
    fun lineOfOneLetterWordsStillGetsSpaces() {
        val lines = LineAssembler().assemble(page("#### #####", "# # # # #"))
        assertEquals(listOf("#### #####", "# # # # #"), lines.map { it.shape() })
    }

    @Test
    fun manyLinesAtEightDegreesWithLongLines() {
        val text = Array(8) { r -> "#".repeat(10 + 3 * r) + " " + "###" }
        val lines = LineAssembler().assemble(page(*text, angleDeg = 8f, ox = 400f, oy = 200f).shuffled(java.util.Random(11)))
        assertEquals(text.map { it }, lines.map { it.shape() })
    }
}
