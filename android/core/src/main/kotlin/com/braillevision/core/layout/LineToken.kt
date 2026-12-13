package com.braillevision.core.layout

import com.braillevision.core.model.DetectedCell
import com.braillevision.core.model.DotPattern

/** One item in a Braille line: a cell, or a gap between words. */
sealed interface LineToken {
    /** A Braille cell. */
    data class Cell(val cell: DetectedCell) : LineToken

    /** A gap between words (one Space however wide the gap is). */
    data object Space : LineToken
}

/** One line of Braille, left to right. */
data class BrailleLine(val tokens: List<LineToken>) {
    /** The tokens that are cells, in order. */
    val cells: List<DetectedCell> get() = tokens.mapNotNull { (it as? LineToken.Cell)?.cell }

    /** Every token's dot pattern in order, with null for a [LineToken.Space]. */
    val patterns: List<DotPattern?>
        get() = tokens.map { if (it is LineToken.Cell) it.cell.pattern else null }
}
