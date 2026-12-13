package com.braillevision.core.reading

import com.braillevision.core.model.DetectedCell
import com.braillevision.core.model.Point

/**
 * One cell kept in the [PageMap] across frames.
 *
 * @property id stable identifier, assigned when the cell is first seen and kept for as long as the cell is in the map.
 * @property cell the cell's averaged view: averaged centre, size, confidence and dot probabilities, with the
 *   pattern re-thresholded at 0.5 from the averaged probabilities.
 * @property observations how many frames have matched this cell (1 when it was only seen once).
 * @property lastSeenMs timestamp of the last frame that matched this cell.
 */
data class MappedCell(val id: Int, val cell: DetectedCell, val observations: Int, val lastSeenMs: Long)

/**
 * What one [PageMap.update] call did.
 *
 * @property matched detections merged into existing mapped cells.
 * @property added detections added as new mapped cells.
 * @property shift the offset applied to the whole map for drift correction, or null when the map was not moved.
 */
data class MapUpdate(val matched: Int, val added: Int, val shift: Point?)

/**
 * Everything the reading logic needs from one camera frame.
 *
 * @property timestampMs frame time in milliseconds.
 * @property frameWidth width of the upright frame in pixels.
 * @property frameHeight height of the upright frame in pixels.
 * @property meanLuma average brightness of the frame, 0..255.
 * @property cells cells found by the dot detector, or null when the detector did not run on this frame.
 * @property fingertip index fingertip in upright frame pixels, or null when no hand was found.
 */
data class FrameObservation(
    val timestampMs: Long,
    val frameWidth: Int,
    val frameHeight: Int,
    val meanLuma: Float,
    val cells: List<DetectedCell>?,
    val fingertip: Point?,
)

/** How the [ReadingSession] behaves. */
enum class ReadingMode {
    /** The finger explores the page and each cell under it is spoken. */
    EXPLORE,

    /** No announcements for the finger; the page is read with [ReadingSession.readPage]. */
    READ_PAGE,
}

/** The kinds of vibration the app plays. */
enum class HapticKind {
    /** The finger moved onto a different cell on the same line. */
    NEW_CELL,

    /** The finger moved onto a cell on a different line. */
    NEW_LINE,

    /** The finger rests on the page but not on any cell. */
    NO_CELL,

    /** The page map became ready to read. */
    PAGE_READY,
}

/** Something the app should say, play or show, produced by the [ReadingSession]. */
sealed interface ReaderEvent {
    /** Speak [text] aloud; [interrupt] stops anything still being spoken first. */
    data class Speak(val text: String, val interrupt: Boolean) : ReaderEvent

    /** Play a vibration of the given [kind]. */
    data class Haptic(val kind: HapticKind) : ReaderEvent

    /** A guidance hint, such as "Move the phone closer." The app also speaks it. */
    data class Hint(val text: String) : ReaderEvent

    /** The page map is ready: [cells] stable cells on [lines] lines. */
    data class PageReady(val cells: Int, val lines: Int) : ReaderEvent

    /**
     * The finger is now on [cell] (null when it left the cells or was lifted).
     *
     * @property lineIndex index of the cell's line in [PageMap.lines], or -1 when none.
     * @property indexInLine index of the cell in that line's [com.braillevision.core.layout.BrailleLine.patterns]
     *   (spaces count), or -1 when none.
     * @property meaning what the cell means in context, as spoken, or null when there is no cell.
     */
    data class FingerOnCell(val cell: MappedCell?, val lineIndex: Int, val indexInLine: Int, val meaning: String?) : ReaderEvent
}
