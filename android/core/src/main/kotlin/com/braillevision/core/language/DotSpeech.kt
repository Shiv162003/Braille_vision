package com.braillevision.core.language

import com.braillevision.core.model.DotPattern

/** Says which dots of a cell are raised, in plain English words for speech. */
object DotSpeech {
    /**
     * Describes [p] as words: "no dots", "dot 1", "dots 1 and 2", "dots 1, 2 and 5".
     */
    fun describe(p: DotPattern): String {
        val dots = p.dots
        return when (dots.size) {
            0 -> "no dots"
            1 -> "dot ${dots[0]}"
            else -> "dots " + dots.dropLast(1).joinToString(", ") + " and " + dots.last()
        }
    }
}
