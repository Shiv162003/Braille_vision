package com.braillevision.core.language

/** The Braille tables this app knows, and which one is used by default. */
object BrailleTables {
    /** The default table: English uncontracted (Grade 1) UEB. */
    val default: BrailleTable = EnglishGrade1Table()

    /** Every available table, the default first. */
    val all: List<BrailleTable> = listOf(default)

    /**
     * The table whose [BrailleTable.id] is [id].
     *
     * @throws IllegalArgumentException when no table has that id.
     */
    fun byId(id: String): BrailleTable =
        all.firstOrNull { it.id == id } ?: throw IllegalArgumentException("Unknown Braille table id: $id")
}
