package com.braillevision.core.language

import com.braillevision.core.model.DotPattern
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertSame
import kotlin.test.assertTrue

class EnglishGrade1TableTest {
    private val table = EnglishGrade1Table()

    /** Unicode Braille to cells; a normal ASCII space becomes null (a word gap). */
    private fun cells(s: String): List<DotPattern?> = s.map { if (it == ' ') null else DotPattern.fromUnicode(it) }

    private fun tr(s: String) = table.translate(cells(s))
    private fun meaning(s: String, index: Int) = table.meaningAt(cells(s), index)

    @Test
    fun identity() {
        assertEquals("en-grade1", table.id)
        assertEquals("English, uncontracted (Grade 1)", table.displayName)
        assertEquals("en-US", table.localeTag)
    }

    @Test
    fun everyLetter() {
        val alphabet = "⠁⠃⠉⠙⠑⠋⠛⠓⠊⠚⠅⠇⠍⠝⠕⠏⠟⠗⠎⠞⠥⠧⠺⠭⠽⠵"
        assertEquals("abcdefghijklmnopqrstuvwxyz", tr(alphabet))
        val expectedDots = listOf(
            "1", "12", "14", "145", "15", "124", "1245", "125", "24", "245",
            "13", "123", "134", "1345", "135", "1234", "12345", "1235", "234", "2345",
            "136", "1236", "2456", "1346", "13456", "1356",
        )
        expectedDots.forEachIndexed { idx, dots ->
            val letter = ('a' + idx).toString()
            assertEquals(letter, table.translate(listOf(DotPattern.parse(dots))), "letter $letter")
            assertEquals(letter, table.meaningAt(listOf(DotPattern.parse(dots)), 0), "spoken $letter")
        }
    }

    @Test
    fun wordsAndSpaces() {
        assertEquals("hello world", tr("⠓⠑⠇⠇⠕ ⠺⠕⠗⠇⠙"))
        assertEquals("", table.translate(emptyList()))
        assertEquals(" ", table.translate(listOf(null)))
    }

    @Test
    fun capitalLetter() {
        assertEquals("Hello", tr("⠠⠓⠑⠇⠇⠕"))
        assertEquals("John Smith", tr("⠠⠚⠕⠓⠝ ⠠⠎⠍⠊⠞⠓"))
        assertEquals("McDonald", tr("⠠⠍⠉⠠⠙⠕⠝⠁⠇⠙"))
    }

    @Test
    fun capitalWordLastsUntilSpace() {
        assertEquals("HELLO world", tr("⠠⠠⠓⠑⠇⠇⠕ ⠺⠕⠗⠇⠙"))
        assertEquals("UEB", tr("⠠⠠⠥⠑⠃"))
    }

    @Test
    fun capitalWordEndsAtCapitalsTerminator() {
        // "CD's": capitals word, C D, capitals terminator, apostrophe, s
        assertEquals("CD's", tr("⠠⠠⠉⠙⠠⠄⠄⠎"))
    }

    @Test
    fun capitalPassageCrossesSpacesUntilTerminator() {
        assertEquals("BIG CAT sat", tr("⠠⠠⠠⠃⠊⠛ ⠉⠁⠞⠠⠄ ⠎⠁⠞"))
    }

    @Test
    fun numbers() {
        assertEquals("123", tr("⠼⠁⠃⠉"))
        assertEquals("1234567890", tr("⠼⠁⠃⠉⠙⠑⠋⠛⠓⠊⠚"))
    }

    @Test
    fun numberModeEndsAtSpace() {
        assertEquals("12 ab", tr("⠼⠁⠃ ⠁⠃"))
    }

    @Test
    fun numberModeEndsAtLetterOutsideAToJ() {
        // "4th" uncontracted: 4, then t (not a-j) ends numeric mode, so h is a letter
        assertEquals("4th", tr("⠼⠙⠞⠓"))
    }

    @Test
    fun grade1IndicatorEndsNumberModeSilently() {
        // "1a": the Grade 1 indicator says the a is a letter
        assertEquals("1a", tr("⠼⠁⠰⠁"))
        assertEquals("b", tr("⠰⠃"))
        assertEquals("ab", tr("⠰⠰⠁⠃"))
    }

    @Test
    fun hyphenEndsNumberMode() {
        assertEquals("555-ab", tr("⠼⠑⠑⠑⠤⠁⠃"))
        assertEquals("555-1234", tr("⠼⠑⠑⠑⠤⠼⠁⠃⠉⠙"))
    }

    @Test
    fun commaAndDecimalPointContinueNumberMode() {
        assertEquals("1,000", tr("⠼⠁⠂⠚⠚⠚"))
        assertEquals("3.5", tr("⠼⠉⠲⠑"))
        assertEquals(".5", tr("⠼⠲⠑"))
        assertEquals("3/4", tr("⠼⠉⠌⠙"))
        assertEquals("100 000", tr("⠼⠁⠚⠚⠐⠚⠚⠚"))
    }

    @Test
    fun capitalSignEndsNumberMode() {
        assertEquals("3D", tr("⠼⠉⠠⠙"))
    }

    @Test
    fun punctuation() {
        assertEquals(",", tr("⠂"))
        assertEquals("a, b; c: d. e! f' g-h", tr("⠁⠂ ⠃⠆ ⠉⠒ ⠙⠲ ⠑⠖ ⠋⠄ ⠛⠤⠓"))
        assertEquals("Yes.", tr("⠠⠽⠑⠎⠲"))
        assertEquals("don't", tr("⠙⠕⠝⠄⠞"))
        assertEquals("well-known", tr("⠺⠑⠇⠇⠤⠅⠝⠕⠺⠝"))
    }

    @Test
    fun numberThenFullStopAtEndOfSentence() {
        assertEquals("I am 5.", tr("⠠⠊ ⠁⠍ ⠼⠑⠲"))
    }

    @Test
    fun twoCellPunctuation() {
        assertEquals("(a)", tr("⠐⠣⠁⠐⠜"))
        assertEquals("[b]", tr("⠨⠣⠃⠨⠜"))
        assertEquals("a/b", tr("⠁⠸⠌⠃"))
        assertEquals("a – b", tr("⠁ ⠠⠤ ⠃"))
        assertEquals("a—b", tr("⠁⠐⠠⠤⠃"))
        assertEquals("‘hi’", tr("⠠⠦⠓⠊⠠⠴"))
    }

    @Test
    fun questionMarkVersusOpeningQuote() {
        assertEquals("Why?", tr("⠠⠺⠓⠽⠦"))
        assertEquals("“Hi?” she said", tr("⠦⠠⠓⠊⠦⠴ ⠎⠓⠑ ⠎⠁⠊⠙"))
        assertEquals("he said “no”", tr("⠓⠑ ⠎⠁⠊⠙ ⠦⠝⠕⠴"))
        // A lone 2-3-6 between spaces is a question mark.
        assertEquals("a ? b", tr("⠁ ⠦ ⠃"))
        assertEquals("?", tr("⠦"))
        // After an opening parenthesis a word starts, so 2-3-6 opens a quote.
        assertEquals("(“a”)", tr("⠐⠣⠦⠁⠴⠐⠜"))
    }

    @Test
    fun unknownPatternsStayAsUnicodeBraille() {
        // dots 4 and dots 4-5-6 alone, and an empty cell, are not in this table
        assertEquals("a⠈b", tr("⠁⠈⠃"))
        assertEquals("⠸", tr("⠸"))
        assertEquals("⠀", table.translate(listOf(DotPattern.EMPTY)))
        // A dot-5 prefix with no known second cell
        assertEquals("⠐a", tr("⠐⠁"))
    }

    @Test
    fun danglingIndicatorsAreSilent() {
        assertEquals("", tr("⠠"))
        assertEquals("", tr("⠼"))
        assertEquals("1 ", tr("⠼⠁⠠ "))
    }

    // ---- meaningAt ----

    @Test
    fun meaningOfLettersAndSpace() {
        assertEquals("a", meaning("⠁⠃", 0))
        assertEquals("b", meaning("⠁⠃", 1))
        assertEquals("space", meaning("⠁ ⠃", 1))
    }

    @Test
    fun meaningOfCapitals() {
        assertEquals("capital sign", meaning("⠠⠃", 0))
        assertEquals("capital B", meaning("⠠⠃", 1))
        assertEquals("a", meaning("⠠⠃⠁", 2))
        assertEquals("capital word sign", meaning("⠠⠠⠁⠃", 0))
        assertEquals("capital word sign", meaning("⠠⠠⠁⠃", 1))
        assertEquals("capital B", meaning("⠠⠠⠁⠃", 3))
        assertEquals("b", meaning("⠠⠠⠁ ⠃", 4))
        assertEquals("capital passage sign", meaning("⠠⠠⠠⠁", 2))
        assertEquals("capital terminator", meaning("⠠⠠⠁⠠⠄⠃", 3))
    }

    @Test
    fun meaningOfNumbers() {
        assertEquals("number sign", meaning("⠼⠁⠃", 0))
        assertEquals("1", meaning("⠼⠁⠃", 1))
        assertEquals("2", meaning("⠼⠁⠃", 2))
        assertEquals("0", meaning("⠼⠚", 1))
        assertEquals("a", meaning("⠼⠁ ⠁", 3))
        assertEquals("point", meaning("⠼⠉⠲⠑", 2))
        assertEquals("full stop", meaning("⠼⠉⠲", 2))
        assertEquals("comma", meaning("⠼⠁⠂⠚⠚⠚", 2))
        assertEquals("grade 1 sign", meaning("⠼⠁⠰⠁", 2))
        assertEquals("a", meaning("⠼⠁⠰⠁", 3))
    }

    @Test
    fun meaningOfPunctuation() {
        val s = "⠂⠆⠒⠲⠖⠄⠤⠴"
        val names = listOf("comma", "semicolon", "colon", "full stop", "exclamation mark", "apostrophe", "hyphen", "closing quote")
        names.forEachIndexed { idx, name -> assertEquals(name, meaning(s, idx)) }
        assertEquals("question mark", meaning("⠁⠦", 1))
        assertEquals("opening quote", meaning("⠦⠁", 0))
        assertEquals("opening parenthesis", meaning("⠐⠣⠁⠐⠜", 0))
        assertEquals("opening parenthesis", meaning("⠐⠣⠁⠐⠜", 1))
        assertEquals("closing parenthesis", meaning("⠐⠣⠁⠐⠜", 4))
        assertEquals("dash", meaning("⠠⠤", 0))
    }

    @Test
    fun meaningOfUnknownUsesDotSpeech() {
        assertEquals("dot 4", meaning("⠈", 0))
        assertEquals("dots 4, 5 and 6", meaning("⠸", 0))
        assertEquals("no dots", table.meaningAt(listOf(DotPattern.EMPTY), 0))
    }

    @Test
    fun meaningAtRejectsBadIndex() {
        assertFailsWith<IllegalArgumentException> { meaning("⠁", 1) }
        assertFailsWith<IllegalArgumentException> { meaning("⠁", -1) }
    }

    @Test
    fun meaningIsDefinedForEveryCellOfEveryPattern() {
        // Every one of the 64 patterns, in every position of a short line, has a non-blank meaning.
        for (bits in 0..63) {
            val line = listOf(DotPattern.parse("6"), DotPattern(bits), null, DotPattern.parse("3456"), DotPattern(bits))
            for (i in line.indices) assertTrue(table.meaningAt(line, i).isNotBlank(), "bits $bits at $i")
            table.translate(line)
        }
    }

    // ---- registry ----

    @Test
    fun tablesRegistry() {
        assertSame(BrailleTables.default, BrailleTables.byId("en-grade1"))
        assertTrue(BrailleTables.default is EnglishGrade1Table)
        assertEquals(listOf("en-grade1"), BrailleTables.all.map { it.id })
        assertFailsWith<IllegalArgumentException> { BrailleTables.byId("hi-bharati") }
    }
}
