package com.braillevision.core.reading

/**
 * Turns what the camera sees into short spoken hints that help a blind user aim the phone.
 *
 * Hints are short, plain and calm, and give directions relative to the phone held in portrait: "left" and
 * "right" are the phone's left and right edges, "top edge" is the edge with the earpiece.
 *
 * At most one hint per call. Only the most important problem is considered: if its hint was given less than
 * [repeatAfterMs] ago, nothing is returned (a lower-priority hint is not given instead, so the user hears
 * one clear instruction at a time). Priority:
 * 1. too dark ([darkLuma]),
 * 2. no Braille seen for [noCellsAfterMs] (only frames where the detector ran count),
 * 3. Braille cut off at one frame edge (a cell box within 2% of the edge, on one side only),
 * 4. cells too small ([minCellHeight], median box height),
 * 5. cells too big ([maxCellHeight]).
 *
 * Keeps state (when Braille was last seen, when each hint was last given). Not thread-safe: call it from one
 * thread, or under a lock.
 *
 * @property minCellHeight below this median cell height in frame pixels the phone should move closer.
 * @property maxCellHeight above this median cell height in frame pixels the phone should move farther away.
 * @property darkLuma below this mean brightness (0..255) the frame is too dark.
 * @property noCellsAfterMs how long without any detected cell before saying so.
 * @property repeatAfterMs the same hint is given at most once in this time.
 */
class GuidanceAdvisor(
    val minCellHeight: Float = 14f,
    val maxCellHeight: Float = 90f,
    val darkLuma: Float = 45f,
    val noCellsAfterMs: Long = 2500,
    val repeatAfterMs: Long = 5000,
) {
    private var lastCellsSeenMs: Long? = null
    private val lastGivenMs = HashMap<String, Long>()

    /** Returns the hint to speak for this frame, or null when there is nothing new to say. */
    fun advise(obs: FrameObservation): String? {
        val now = obs.timestampMs
        val cells = obs.cells
        if (lastCellsSeenMs == null || !cells.isNullOrEmpty()) lastCellsSeenMs = now

        val hint = when {
            obs.meanLuma < darkLuma -> TOO_DARK
            cells != null && cells.isEmpty() && now - (lastCellsSeenMs ?: now) >= noCellsAfterMs -> NO_BRAILLE
            !cells.isNullOrEmpty() -> cutOffHint(obs) ?: sizeHint(cells.map { it.height })
            else -> null
        } ?: return null

        val last = lastGivenMs[hint]
        if (last != null && now - last < repeatAfterMs) return null
        lastGivenMs[hint] = now
        return hint
    }

    /** Forgets when Braille was last seen and which hints were given, as for a new page. */
    fun reset() {
        lastCellsSeenMs = null
        lastGivenMs.clear()
    }

    private fun cutOffHint(obs: FrameObservation): String? {
        val cells = obs.cells ?: return null
        val mx = EDGE_FRACTION * obs.frameWidth
        val my = EDGE_FRACTION * obs.frameHeight
        val left = cells.any { it.box.left <= mx }
        val right = cells.any { it.box.right >= obs.frameWidth - mx }
        val top = cells.any { it.box.top <= my }
        val bottom = cells.any { it.box.bottom >= obs.frameHeight - my }
        val sides = listOf(left, right, top, bottom).count { it }
        if (sides != 1) return null
        return when {
            left -> CUT_LEFT
            right -> CUT_RIGHT
            top -> CUT_TOP
            else -> CUT_BOTTOM
        }
    }

    private fun sizeHint(heights: List<Float>): String? {
        val s = heights.sorted()
        val m = s.size / 2
        val median = if (s.size % 2 == 1) s[m] else (s[m - 1] + s[m]) / 2f
        return when {
            median < minCellHeight -> TOO_SMALL
            median > maxCellHeight -> TOO_BIG
            else -> null
        }
    }

    /** The hint texts, so the app and tests can refer to them. */
    companion object {
        /** Given when the frame is too dark. */
        const val TOO_DARK = "It's too dark. Turn on the light."

        /** Given when no Braille has been seen for a while. */
        const val NO_BRAILLE = "I can't see Braille. Point the camera at the page."

        /** Given when Braille is cut off at the left edge of the frame. */
        const val CUT_LEFT = "Braille is cut off on the left. Move the phone left."

        /** Given when Braille is cut off at the right edge of the frame. */
        const val CUT_RIGHT = "Braille is cut off on the right. Move the phone right."

        /** Given when Braille is cut off at the top edge of the frame. */
        const val CUT_TOP = "Braille is cut off at the top. Move the phone toward its top edge."

        /** Given when Braille is cut off at the bottom edge of the frame. */
        const val CUT_BOTTOM = "Braille is cut off at the bottom. Move the phone toward its bottom edge."

        /** Given when the cells look too small. */
        const val TOO_SMALL = "Move the phone closer."

        /** Given when the cells look too big. */
        const val TOO_BIG = "Move the phone farther away."

        private const val EDGE_FRACTION = 0.02f
    }
}
