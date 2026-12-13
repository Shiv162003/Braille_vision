package com.braillevision.core.reading

import com.braillevision.core.language.BrailleTable
import com.braillevision.core.language.DotSpeech
import com.braillevision.core.layout.BrailleLine
import com.braillevision.core.layout.LineAssembler
import com.braillevision.core.layout.LineToken
import com.braillevision.core.model.DetectedCell

/**
 * The reading logic: turns camera observations into what to say and play.
 *
 * Detections build the [pageMap]. The fingertip is looked up on that map (the finger hides the dots, so they
 * are never read through it). In [ReadingMode.EXPLORE] mode, when the finger rests on a cell for [dwellMs],
 * the cell's meaning is spoken with a short vibration.
 *
 * Finger rules:
 * - The cell under the finger must stay the same for [dwellMs] before it is announced (debounce).
 * - A cell is not announced twice in a row. It is announced again after the finger was announced on another
 *   cell, after the finger rested on no cell for [dwellMs], or after the finger was lifted.
 * - Lifting the finger resets the dwell, but [repeatLast] still repeats the last announced cell.
 * - Finger on the page (the map has stable cells) but on no cell for [dwellMs]: one Haptic(NO_CELL), and a
 *   FingerOnCell with no cell if a cell had been announced; again only after the finger has been on a cell or
 *   lifted.
 *
 * Not thread-safe: the app calls [onFrame] on its analysis thread and the button actions under the same lock.
 *
 * @property table the Braille code used to translate cells; may be changed at any time.
 * @property pageMap the cells of the page.
 * @property advisor gives the guidance hints.
 * @property dwellMs how long the finger must rest on a cell (or off the cells) before it counts.
 * @property pageReadyCells how many stable cells make the page ready.
 */
class ReadingSession(
    var table: BrailleTable,
    val pageMap: PageMap = PageMap(),
    val advisor: GuidanceAdvisor = GuidanceAdvisor(),
    val dwellMs: Long = 250,
    val pageReadyCells: Int = 6,
) {
    /** Explore with the finger, or only read the page on request. Changing it restarts the finger dwell. */
    var mode: ReadingMode = ReadingMode.EXPLORE
        set(value) {
            if (field != value) clearFinger()
            field = value
        }

    private val assembler = LineAssembler()

    // Lines cache, rebuilt when the page map's revision changes.
    private var cachedRevision = -1L
    private var cachedLines: List<BrailleLine> = emptyList()

    private var pageReadyAnnounced = false

    // Finger state.
    private var candidateId: Int? = null          // NO_CELL_ID for "on the page but on no cell"
    private var candidateSinceMs = 0L
    private var currentAnnouncedId: Int? = null   // the cell the finger is announced to be on, for dedupe
    private var noCellSignalled = false
    private var lastLineIndex = -1

    // Kept across lifts for repeatLast.
    private var lastAnnounced: MappedCell? = null
    private var lastMeaning: String? = null

    /**
     * Feeds one frame and returns what to say and play, in order.
     *
     * - Detections (when present) update the page map, with the fingertip as occluder (radius 1.5 * median
     *   stable cell height, or 40 px when there are no stable cells).
     * - The first time the map has [pageReadyCells] stable cells: PageReady, Speak("Page ready. N lines found.
     *   Put your finger on the Braille."), Haptic(PAGE_READY).
     * - EXPLORE: finger rules as described on the class; a new cell gives FingerOnCell, Speak(meaning,
     *   interrupt = true) and Haptic(NEW_CELL), or Haptic(NEW_LINE) when its line differs from the last
     *   announced cell's line.
     * - Hints from the [advisor] become Hint events, except while the finger is on a cell (the advisor is not
     *   asked then, so a suppressed hint is not counted as given).
     */
    fun onFrame(obs: FrameObservation): List<ReaderEvent> {
        val events = ArrayList<ReaderEvent>()
        val finger = obs.fingertip

        obs.cells?.let { cells ->
            val radius = if (finger != null) occluderRadius() else 0f
            pageMap.update(cells, obs.timestampMs, finger, radius)
            if (!pageReadyAnnounced) {
                val stable = pageMap.stableCells().size
                if (stable >= pageReadyCells) {
                    pageReadyAnnounced = true
                    val n = lines().size
                    val linesText = if (n == 1) "1 line found" else "$n lines found"
                    events += ReaderEvent.PageReady(stable, n)
                    events += ReaderEvent.Speak("Page ready. $linesText. Put your finger on the Braille.", interrupt = true)
                    events += ReaderEvent.Haptic(HapticKind.PAGE_READY)
                }
            }
        }

        var fingerOnCell = false
        if (mode == ReadingMode.EXPLORE && finger != null) {
            val cell = pageMap.cellAt(finger)
            fingerOnCell = cell != null
            trackFinger(cell, obs.timestampMs, events)
        } else if (finger == null) {
            liftFinger(events)
        }

        if (!fingerOnCell) {
            advisor.advise(obs)?.let { events += ReaderEvent.Hint(it) }
        }
        return events
    }

    /** All stable lines translated with [table], joined with ". " pauses; "I can't see any Braille yet." when empty. */
    fun readPage(): ReaderEvent.Speak {
        val text = lines()
            .map { table.translate(it.patterns).trim() }
            .filter { it.isNotEmpty() }
            .joinToString(". ")
        return ReaderEvent.Speak(text.ifEmpty { NOTHING_YET }, interrupt = true)
    }

    /** Repeats the last announced cell's meaning, adding its dots: "b, dots 1 and 2". Null when none yet. */
    fun repeatLast(): ReaderEvent.Speak? {
        val cell = lastAnnounced ?: return null
        val meaning = lastMeaning ?: return null
        return ReaderEvent.Speak("$meaning, ${DotSpeech.describe(cell.cell.pattern)}", interrupt = true)
    }

    /** Clears the page map and all reading state, for a new page. The mode and table are kept. */
    fun reset() {
        pageMap.clear()
        advisor.reset()
        cachedRevision = -1L
        cachedLines = emptyList()
        pageReadyAnnounced = false
        clearFinger()
        lastLineIndex = -1
        lastAnnounced = null
        lastMeaning = null
    }

    private fun trackFinger(cell: MappedCell?, now: Long, events: MutableList<ReaderEvent>) {
        val key = cell?.id ?: NO_CELL_ID
        if (key != candidateId) {
            candidateId = key
            candidateSinceMs = now
            if (cell != null) noCellSignalled = false
        }
        if (now - candidateSinceMs < dwellMs) return

        if (cell != null) {
            if (cell.id == currentAnnouncedId) return
            announce(cell, events)
        } else if (!noCellSignalled && pageMap.stableCells().isNotEmpty()) {
            noCellSignalled = true
            events += ReaderEvent.Haptic(HapticKind.NO_CELL)
            if (currentAnnouncedId != null) {
                currentAnnouncedId = null
                events += ReaderEvent.FingerOnCell(null, -1, -1, null)
            }
        }
    }

    private fun announce(cell: MappedCell, events: MutableList<ReaderEvent>) {
        val (lineIndex, indexInLine) = locate(cell)
        val meaning = if (lineIndex >= 0) {
            table.meaningAt(lines()[lineIndex].patterns, indexInLine)
        } else {
            table.meaningAt(listOf(cell.cell.pattern), 0)
        }
        val kind = if (lastLineIndex >= 0 && lineIndex >= 0 && lineIndex != lastLineIndex) {
            HapticKind.NEW_LINE
        } else {
            HapticKind.NEW_CELL
        }
        events += ReaderEvent.FingerOnCell(cell, lineIndex, indexInLine, meaning)
        events += ReaderEvent.Speak(meaning, interrupt = true)
        events += ReaderEvent.Haptic(kind)
        currentAnnouncedId = cell.id
        if (lineIndex >= 0) lastLineIndex = lineIndex
        lastAnnounced = cell
        lastMeaning = meaning
    }

    private fun liftFinger(events: MutableList<ReaderEvent>) {
        if (currentAnnouncedId != null) events += ReaderEvent.FingerOnCell(null, -1, -1, null)
        clearFinger()
    }

    private fun clearFinger() {
        candidateId = null
        candidateSinceMs = 0L
        currentAnnouncedId = null
        noCellSignalled = false
    }

    /** Line index and index within that line's patterns of [cell], or (-1, -1) when it is in no line. */
    private fun locate(cell: MappedCell): Pair<Int, Int> {
        val target = cell.cell
        val lines = lines()
        for ((li, line) in lines.withIndex()) {
            for ((ti, token) in line.tokens.withIndex()) {
                if (token is LineToken.Cell && sameCell(token.cell, target)) return li to ti
            }
        }
        return -1 to -1
    }

    private fun sameCell(a: DetectedCell, b: DetectedCell): Boolean =
        a === b || a == b || (a.cx == b.cx && a.cy == b.cy && a.pattern == b.pattern)

    private fun lines(): List<BrailleLine> {
        if (cachedRevision != pageMap.revision) {
            cachedLines = pageMap.lines(assembler)
            cachedRevision = pageMap.revision
        }
        return cachedLines
    }

    private fun occluderRadius(): Float {
        val heights = pageMap.stableCells().map { it.cell.height }.sorted()
        if (heights.isEmpty()) return DEFAULT_OCCLUDER_RADIUS
        val m = heights.size / 2
        val median = if (heights.size % 2 == 1) heights[m] else (heights[m - 1] + heights[m]) / 2f
        return OCCLUDER_FACTOR * median
    }

    /** Texts and constants used by [ReadingSession]. */
    companion object {
        /** What [readPage] says when the map has no stable lines. */
        const val NOTHING_YET = "I can't see any Braille yet."

        /** Occluder radius when the map has no stable cells, in frame pixels. */
        const val DEFAULT_OCCLUDER_RADIUS = 40f

        /** Occluder radius as a multiple of the median stable cell height. */
        const val OCCLUDER_FACTOR = 1.5f

        private const val NO_CELL_ID = -1
    }
}
