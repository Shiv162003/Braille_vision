package com.braillevision.core.language

import com.braillevision.core.model.DotPattern
import kotlin.test.Test
import kotlin.test.assertEquals

class DotSpeechTest {
    @Test
    fun describesDots() {
        assertEquals("no dots", DotSpeech.describe(DotPattern.EMPTY))
        assertEquals("dot 1", DotSpeech.describe(DotPattern.of(1)))
        assertEquals("dot 6", DotSpeech.describe(DotPattern.of(6)))
        assertEquals("dots 1 and 2", DotSpeech.describe(DotPattern.of(1, 2)))
        assertEquals("dots 1, 2 and 5", DotSpeech.describe(DotPattern.of(5, 2, 1)))
        assertEquals("dots 1, 2, 3, 4, 5 and 6", DotSpeech.describe(DotPattern(63)))
    }
}
