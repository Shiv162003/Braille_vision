package com.braillevision.core.language

import com.braillevision.core.model.DotPattern

/**
 * Unified English Braille (UEB), uncontracted (Grade 1).
 *
 * ## Supported
 * - Letters a-z.
 * - Capital letter indicator (dot 6): the next letter is a capital.
 * - Capitals word indicator (dots 6, 6): letters are capitals until a space or the capitals
 *   terminator (dots 6, 3). Punctuation inside the word does not end it (so "CD's" is written
 *   with a terminator before the "s", as UEB does).
 * - Capitals passage indicator (dots 6, 6, 6): letters are capitals, across spaces, until the
 *   capitals terminator (dots 6, 3).
 * - Numeric indicator (dots 3, 4, 5, 6): letters a-j read as digits 1-9 and 0. Following UEB
 *   numeric mode, the mode continues through a comma (dot 2), a full stop / decimal point
 *   (dots 2, 5, 6), the numeric space (dot 5, only when a digit follows) and the simple fraction
 *   line (dots 3, 4, only when a digit follows). Anything else ends it: a space, any other letter
 *   or symbol, an indicator, or the Grade 1 indicator (dots 5, 6), which UEB uses to show that
 *   a following a-j is a letter.
 * - Grade 1 indicators (dots 5, 6 as symbol, word or passage indicator, and the Grade 1
 *   terminator dots 5, 6 + 3 after a Grade 1 word or passage indicator): read silently in text.
 * - Punctuation: comma 2, semicolon 23, colon 25, full stop 256, exclamation mark 235,
 *   question mark 236, apostrophe 3, hyphen 36, closing double quote 356, dash (6, 36),
 *   long dash (5, 6, 36), opening and closing parenthesis (5, 126 / 5, 345), opening and closing
 *   square bracket (46, 126 / 46, 345), slash (456, 34), opening and closing single quote
 *   (6, 236 / 6, 356).
 *
 * ## The dots 2-3-6 rule
 * In UEB dots 2, 3, 6 are both the question mark and the (nonspecific) opening double quote.
 * This table reads them as an **opening quote** when they start a word (first cell of the line,
 * after a space, or right after an opening parenthesis, bracket or quote) **and** are followed
 * by a non-space cell. Everywhere else they read as a **question mark**. A lone 2-3-6 between
 * spaces is therefore a question mark.
 *
 * ## Not supported (read as raw Unicode Braille in text, and as their dots in speech)
 * - Contractions (Grade 2), Bharati / Hindi and any other language.
 * - Typeform indicators (italic, bold, underline, script), specific quotation marks (for
 *   example 2-3-6 with a prefix other than dot 6), curly braces, currency and other signs such
 *   as @, &, %, $, #, the minus and other maths symbols, accented letters, the line continuation
 *   indicator, and 8-dot Braille.
 * - A capital indicator or number sign that is not followed by something it applies to is read
 *   silently in text (its meaning is still spoken by [meaningAt]).
 * - A cell with no raised dots is treated as an unknown pattern (Unicode U+2800, "no dots").
 */
class EnglishGrade1Table : BrailleTable {
    /** "en-grade1". */
    override val id: String = "en-grade1"

    /** "English, uncontracted (Grade 1)". */
    override val displayName: String = "English, uncontracted (Grade 1)"

    /** "en-US". */
    override val localeTag: String = "en-US"

    /** Translates a line of cells (`null` = space) into text. See the class notes for the rules. */
    override fun translate(cells: List<DotPattern?>): String =
        tokenize(cells).joinToString("") { it.text }

    /**
     * What the cell at [index] means in context. Every cell of a multi-cell symbol or indicator
     * speaks the whole symbol (both cells of "5, 126" say "opening parenthesis").
     *
     * @throws IllegalArgumentException when [index] is not a valid index of [cells].
     */
    override fun meaningAt(cells: List<DotPattern?>, index: Int): String {
        require(index in cells.indices) { "index $index is outside 0..${cells.size - 1}" }
        return tokenize(cells).first { index >= it.start && index < it.end }.spoken
    }

    /** One translated unit covering cells [start] until [end] (exclusive). */
    private data class Token(val start: Int, val end: Int, val text: String, val spoken: String)

    private fun tokenize(cells: List<DotPattern?>): List<Token> {
        val out = ArrayList<Token>(cells.size)
        var capsLetter = false
        var capsWord = false
        var capsPassage = false
        var numeric = false
        var grade1Word = false
        var grade1Passage = false
        var wordStart = true

        fun bitsAt(k: Int): Int? = cells.getOrNull(k)?.bits
        fun isDigitCell(k: Int): Boolean = bitsAt(k)?.let { it in DIGITS } ?: false

        var i = 0
        while (i < cells.size) {
            val cell = cells[i]
            if (cell == null) {
                out += Token(i, i + 1, " ", "space")
                numeric = false
                capsLetter = false
                capsWord = false
                grade1Word = false
                wordStart = true
                i++
                continue
            }
            val b = cell.bits
            val n1 = bitsAt(i + 1)
            val n2 = bitsAt(i + 2)

            // Numeric mode continuations (UEB numeric mode).
            if (numeric) {
                val digit = DIGITS[b]
                val continuation: Token? = when {
                    digit != null -> Token(i, i + 1, digit, digit)
                    b == COMMA -> Token(i, i + 1, ",", "comma")
                    b == FULL_STOP -> Token(i, i + 1, ".", if (isDigitCell(i + 1)) "point" else "full stop")
                    b == DOT5 && isDigitCell(i + 1) -> Token(i, i + 1, " ", "numeric space")
                    b == FRACTION_LINE && isDigitCell(i + 1) -> Token(i, i + 1, "/", "fraction line")
                    else -> null
                }
                if (continuation != null) {
                    out += continuation
                    wordStart = false
                    i++
                    continue
                }
                numeric = false // anything else ends numeric mode, then reads normally below
            }

            when {
                b == CAPITAL -> when {
                    n1 == CAPITAL && n2 == CAPITAL -> {
                        out += Token(i, i + 3, "", "capital passage sign")
                        capsPassage = true
                        capsLetter = false
                        i += 3
                    }
                    n1 == CAPITAL -> {
                        out += Token(i, i + 2, "", "capital word sign")
                        capsWord = true
                        capsLetter = false
                        i += 2
                    }
                    n1 == APOSTROPHE -> {
                        out += Token(i, i + 2, "", "capital terminator")
                        capsWord = false
                        capsPassage = false
                        capsLetter = false
                        i += 2
                    }
                    n1 == HYPHEN -> {
                        out += Token(i, i + 2, "–", "dash")
                        capsLetter = false
                        wordStart = false
                        i += 2
                    }
                    n1 == QUESTION -> {
                        out += Token(i, i + 2, "‘", "opening single quote")
                        capsLetter = false
                        wordStart = true
                        i += 2
                    }
                    n1 == CLOSE_QUOTE -> {
                        out += Token(i, i + 2, "’", "closing single quote")
                        capsLetter = false
                        wordStart = false
                        i += 2
                    }
                    else -> {
                        out += Token(i, i + 1, "", "capital sign")
                        capsLetter = true
                        i++
                    }
                }

                b == NUMBER_SIGN -> {
                    out += Token(i, i + 1, "", "number sign")
                    numeric = true
                    capsLetter = false
                    i++
                }

                b == GRADE1 -> when {
                    n1 == GRADE1 && n2 == GRADE1 -> {
                        out += Token(i, i + 3, "", "grade 1 passage sign")
                        grade1Passage = true
                        i += 3
                    }
                    n1 == GRADE1 -> {
                        out += Token(i, i + 2, "", "grade 1 word sign")
                        grade1Word = true
                        i += 2
                    }
                    n1 == APOSTROPHE && (grade1Word || grade1Passage) -> {
                        out += Token(i, i + 2, "", "grade 1 terminator")
                        grade1Word = false
                        grade1Passage = false
                        i += 2
                    }
                    else -> {
                        out += Token(i, i + 1, "", "grade 1 sign")
                        i++
                    }
                }

                b == DOT5 && n1 == CAPITAL && n2 == HYPHEN -> {
                    out += Token(i, i + 3, "—", "long dash")
                    capsLetter = false
                    wordStart = false
                    i += 3
                }

                b == DOT5 && n1 == OPEN_GROUP -> {
                    out += Token(i, i + 2, "(", "opening parenthesis")
                    capsLetter = false
                    wordStart = true
                    i += 2
                }

                b == DOT5 && n1 == CLOSE_GROUP -> {
                    out += Token(i, i + 2, ")", "closing parenthesis")
                    capsLetter = false
                    wordStart = false
                    i += 2
                }

                b == DOTS46 && n1 == OPEN_GROUP -> {
                    out += Token(i, i + 2, "[", "opening square bracket")
                    capsLetter = false
                    wordStart = true
                    i += 2
                }

                b == DOTS46 && n1 == CLOSE_GROUP -> {
                    out += Token(i, i + 2, "]", "closing square bracket")
                    capsLetter = false
                    wordStart = false
                    i += 2
                }

                b == DOTS456 && n1 == FRACTION_LINE -> {
                    out += Token(i, i + 2, "/", "slash")
                    capsLetter = false
                    wordStart = false
                    i += 2
                }

                b == QUESTION -> {
                    val opening = wordStart && n1 != null
                    out += if (opening) {
                        Token(i, i + 1, "“", "opening quote")
                    } else {
                        Token(i, i + 1, "?", "question mark")
                    }
                    capsLetter = false
                    wordStart = opening
                    i++
                }

                b in LETTERS -> {
                    val letter = LETTERS.getValue(b)
                    val upper = capsLetter || capsWord || capsPassage
                    out += if (upper) {
                        Token(i, i + 1, letter.uppercaseChar().toString(), "capital ${letter.uppercaseChar()}")
                    } else {
                        Token(i, i + 1, letter.toString(), letter.toString())
                    }
                    capsLetter = false
                    wordStart = false
                    i++
                }

                b in PUNCTUATION -> {
                    val (text, spoken) = PUNCTUATION.getValue(b)
                    out += Token(i, i + 1, text, spoken)
                    capsLetter = false
                    wordStart = false
                    i++
                }

                else -> {
                    out += Token(i, i + 1, cell.unicode.toString(), DotSpeech.describe(cell))
                    capsLetter = false
                    wordStart = false
                    i++
                }
            }
        }
        return out
    }

    private companion object {
        fun bits(dots: String): Int = DotPattern.parse(dots).bits

        val CAPITAL = bits("6")
        val NUMBER_SIGN = bits("3456")
        val GRADE1 = bits("56")
        val DOT5 = bits("5")
        val DOTS46 = bits("46")
        val DOTS456 = bits("456")
        val OPEN_GROUP = bits("126")
        val CLOSE_GROUP = bits("345")
        val FRACTION_LINE = bits("34")
        val COMMA = bits("2")
        val FULL_STOP = bits("256")
        val APOSTROPHE = bits("3")
        val HYPHEN = bits("36")
        val QUESTION = bits("236")
        val CLOSE_QUOTE = bits("356")

        /** Letters a-z by pattern bits. */
        val LETTERS: Map<Int, Char> = listOf(
            "1", "12", "14", "145", "15", "124", "1245", "125", "24", "245", // a-j
            "13", "123", "134", "1345", "135", "1234", "12345", "1235", "234", "2345", // k-t
            "136", "1236", "2456", "1346", "13456", "1356", // u v w x y z
        ).mapIndexed { idx, dots -> bits(dots) to ('a' + idx) }.toMap()

        /** Digits 1-9, 0 (letters a-j in numeric mode) by pattern bits. */
        val DIGITS: Map<Int, String> = listOf("1", "12", "14", "145", "15", "124", "1245", "125", "24", "245")
            .mapIndexed { idx, dots -> bits(dots) to ((idx + 1) % 10).toString() }.toMap()

        /** Single-cell punctuation by pattern bits: text and spoken name. (2-3-6 is handled separately.) */
        val PUNCTUATION: Map<Int, Pair<String, String>> = mapOf(
            bits("2") to ("," to "comma"),
            bits("23") to (";" to "semicolon"),
            bits("25") to (":" to "colon"),
            bits("256") to ("." to "full stop"),
            bits("235") to ("!" to "exclamation mark"),
            bits("3") to ("'" to "apostrophe"),
            bits("36") to ("-" to "hyphen"),
            bits("356") to ("”" to "closing quote"),
        )
    }
}
