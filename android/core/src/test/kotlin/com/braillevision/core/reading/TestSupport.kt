package com.braillevision.core.reading

import com.braillevision.core.language.BrailleTable
import com.braillevision.core.model.DetectedCell
import com.braillevision.core.model.DotPattern

/** Builds a detection with confident probabilities matching [pattern]. */
internal fun cell(
    cx: Float,
    cy: Float,
    pattern: DotPattern = DotPattern.of(1),
    confidence: Float = 0.9f,
    width: Float = 20f,
    height: Float = 30f,
    probs: List<Float>? = null,
): DetectedCell = DetectedCell(
    cx = cx, cy = cy, width = width, height = height,
    pattern = pattern, confidence = confidence,
    dotProbabilities = probs ?: (1..6).map { if (pattern.has(it)) 0.9f else 0.1f },
)

/** A tiny table so reading tests don't depend on the real English rules. a..f only. */
internal class FakeTable : BrailleTable {
    override val id = "fake"
    override val displayName = "Fake"
    override val localeTag = "en-US"

    private val letters = mapOf(
        DotPattern.parse("1") to "a",
        DotPattern.parse("12") to "b",
        DotPattern.parse("14") to "c",
        DotPattern.parse("145") to "d",
        DotPattern.parse("15") to "e",
        DotPattern.parse("124") to "f",
    )

    override fun translate(cells: List<DotPattern?>): String =
        cells.joinToString("") { if (it == null) " " else letters[it] ?: "?" }

    override fun meaningAt(cells: List<DotPattern?>, index: Int): String {
        require(index in cells.indices)
        val p = cells[index] ?: return "space"
        return letters[p] ?: "unknown"
    }
}
