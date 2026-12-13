package com.braillevision.core.language

import com.braillevision.core.model.DotPattern

/**
 * Turns Braille cells into text and into words to speak.
 *
 * A line is given as a list of cells in reading order, where `null` stands for a space
 * (a gap between words). Implementations apply the code's indicators (capital, number and
 * so on) so the same cell can mean different things in different places.
 */
interface BrailleTable {
    /** Stable identifier, for example "en-grade1". */
    val id: String

    /** Name to show and speak, for example "English, uncontracted (Grade 1)". */
    val displayName: String

    /** BCP-47 language tag for TextToSpeech, for example "en-US". */
    val localeTag: String

    /** Translates a line of cells (`null` = space) into text, applying indicators (capital, number). */
    fun translate(cells: List<DotPattern?>): String

    /**
     * What the cell at [index] means in context, as words to speak, for example "a", "capital B",
     * "1", "number sign", "comma" or "space". A pattern the table does not know is described by its
     * dots through [DotSpeech], for example "dots 1, 2 and 5".
     *
     * @throws IllegalArgumentException when [index] is not a valid index of [cells].
     */
    fun meaningAt(cells: List<DotPattern?>, index: Int): String
}
