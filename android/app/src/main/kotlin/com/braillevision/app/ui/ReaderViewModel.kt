package com.braillevision.app.ui

import android.app.Application
import android.content.Context
import android.util.Log
import android.view.accessibility.AccessibilityManager
import androidx.annotation.StringRes
import androidx.lifecycle.AndroidViewModel
import com.braillevision.app.R
import com.braillevision.app.camera.AnalyzedFrame
import com.braillevision.app.ml.DotDetector
import com.braillevision.app.ml.FingerTracker
import com.braillevision.app.ml.FrameDebug
import com.braillevision.app.ml.FrameProcessor
import com.braillevision.app.output.HapticOutput
import com.braillevision.app.output.SpeechOutput
import com.braillevision.core.language.BrailleTables
import com.braillevision.core.model.DetectedCell
import com.braillevision.core.model.Point
import com.braillevision.core.reading.FrameObservation
import com.braillevision.core.reading.ReaderEvent
import com.braillevision.core.reading.ReadingMode
import com.braillevision.core.reading.ReadingSession
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import java.util.concurrent.Executor
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException

/** One cell for the overlay to draw, in upright frame pixels. */
data class OverlayCell(val cell: DetectedCell, val highlighted: Boolean)

/**
 * Everything the reader screen shows.
 *
 * @property cells cells to draw: the latest detections until the page map is ready, then the map's stable cells.
 * @property frameWidth width of the upright camera frame the cells are measured in (0 before the first frame).
 * @property frameHeight height of that frame.
 * @property fingertip index fingertip in upright frame pixels, or null when no hand is seen.
 * @property lastMeaning what the last announced cell means, or null when none yet.
 * @property status the latest status or hint; the screen marks it as a polite live region for TalkBack.
 * @property mode the reading mode.
 * @property pageReady true once the page map has enough stable cells to read.
 * @property fps analysed frames per second (smoothed).
 * @property detectMs time of the last dot detection run in milliseconds.
 * @property fingerTrackingAvailable false when the hand model could not be loaded.
 * @property modelError a message when the dot model could not be loaded, otherwise null.
 * @property torchOn whether the phone light should be on.
 */
data class ReaderUiState(
    val cells: List<OverlayCell> = emptyList(),
    val frameWidth: Int = 0,
    val frameHeight: Int = 0,
    val fingertip: Point? = null,
    val lastMeaning: String? = null,
    val status: String = "",
    val mode: ReadingMode = ReadingMode.EXPLORE,
    val pageReady: Boolean = false,
    val fps: Float = 0f,
    val detectMs: Long = 0L,
    val fingerTrackingAvailable: Boolean = true,
    val modelError: String? = null,
    val torchOn: Boolean = false,
)

/**
 * Connects the camera frames, the models and the reading logic to speech, vibration and the UI.
 *
 * Threading: camera frames arrive on [analysisExecutor], one at a time. The models are created on that
 * same thread (so loading them never blocks the UI), and [FrameProcessor.process] and
 * [ReadingSession.onFrame] run there. Button actions run on the main thread and touch the session only
 * under [sessionLock]. UI state is published through [uiState].
 */
class ReaderViewModel(application: Application) : AndroidViewModel(application) {

    private val executorService: ExecutorService = Executors.newSingleThreadExecutor { runnable ->
        Thread(runnable, "braille-analysis").apply { priority = Thread.NORM_PRIORITY }
    }

    /**
     * The single analysis thread. Work handed to it after the view model is cleared is dropped
     * instead of throwing, so a late camera frame cannot crash the app.
     */
    val analysisExecutor: Executor = Executor { command ->
        if (!executorService.isShutdown) {
            try {
                executorService.execute(command)
            } catch (_: RejectedExecutionException) {
                // Shutting down; nothing to do.
            }
        }
    }

    private val sessionLock = Any()
    private val session = ReadingSession(BrailleTables.default)

    // SpeechOutput keeps the latest message until its engine is ready, then speaks it.
    private val speech: SpeechOutput = SpeechOutput(application)
    private val haptics = HapticOutput(application)

    // Created and used only on the analysis thread.
    @Volatile private var detector: DotDetector? = null
    @Volatile private var fingerTracker: FingerTracker? = null
    @Volatile private var frameProcessor: FrameProcessor? = null

    @Volatile private var lastObservationMs: Long = -1L
    @Volatile private var smoothedFps: Float = 0f
    @Volatile private var highlightedCellId: Int? = null

    private val _uiState = MutableStateFlow(ReaderUiState(status = text(R.string.status_starting)))

    /** The screen's state. Updated from the analysis thread and the main thread. */
    val uiState: StateFlow<ReaderUiState> = _uiState.asStateFlow()

    init {
        speech.setLocale(session.table.localeTag)
        analysisExecutor.execute { createModels() }
    }

    private fun createModels() {
        val context: Context = getApplication<Application>()
        val dots: DotDetector? = try {
            DotDetector(context)
        } catch (t: Throwable) {
            Log.e(TAG, "Could not load the Braille dot model", t)
            null
        }
        val finger: FingerTracker? = try {
            FingerTracker.createOrNull(context)
        } catch (t: Throwable) {
            Log.e(TAG, "Could not load the hand model", t)
            null
        }
        fingerTracker = finger
        if (dots == null) {
            val message = text(R.string.error_model_missing)
            _uiState.update { it.copy(modelError = message, status = message, fingerTrackingAvailable = finger != null) }
            announce(message)
            return
        }
        detector = dots
        frameProcessor = FrameProcessor(dots, finger) { observation, debug -> onObservation(observation, debug) }
        _uiState.update { it.copy(status = text(R.string.status_looking), fingerTrackingAvailable = finger != null) }
        if (finger == null) {
            announce(text(R.string.warning_no_finger_tracking))
        }
    }

    /** Called by the camera on the analysis thread for every frame. */
    fun onFrame(frame: AnalyzedFrame) {
        frameProcessor?.process(frame)
    }

    /** Called on the analysis thread with each frame's observation. */
    private fun onObservation(observation: FrameObservation, debug: FrameDebug) {
        updateFps(observation.timestampMs)

        val result: Pair<List<ReaderEvent>, List<OverlayCell>?> = synchronized(sessionLock) {
            val frameEvents = session.onFrame(observation)
            for (event in frameEvents) {
                if (event is ReaderEvent.FingerOnCell) {
                    highlightedCellId = event.cell?.id
                }
            }
            val ready = _uiState.value.pageReady || frameEvents.any { it is ReaderEvent.PageReady }
            val mapCells: List<OverlayCell>? = if (ready) {
                val highlight = highlightedCellId
                session.pageMap.stableCells().map { OverlayCell(it.cell, it.id == highlight) }
            } else {
                null
            }
            Pair(frameEvents, mapCells)
        }
        val events: List<ReaderEvent> = result.first
        val stable: List<OverlayCell>? = result.second

        var status: String? = null
        var lastMeaning: String? = null
        var pageReadyEvent = false
        for (event in events) {
            when (event) {
                is ReaderEvent.Speak -> speak(event.text, event.interrupt)
                is ReaderEvent.Haptic -> haptics.play(event.kind)
                is ReaderEvent.Hint -> {
                    status = event.text
                    announce(event.text)
                }
                is ReaderEvent.PageReady -> {
                    pageReadyEvent = true
                    frameProcessor?.mapReady = true
                    status = text(R.string.status_page_ready, event.cells, event.lines)
                }
                is ReaderEvent.FingerOnCell -> {
                    val meaning = event.meaning
                    if (event.cell != null && meaning != null) {
                        lastMeaning = meaning
                        status = if (event.lineIndex >= 0 && event.indexInLine >= 0) {
                            text(R.string.status_cell, event.lineIndex + 1, event.indexInLine + 1, meaning)
                        } else {
                            meaning
                        }
                    }
                }
                else -> Unit
            }
        }

        val frameCells: List<OverlayCell>? = observation.cells?.map { OverlayCell(it, false) }
        _uiState.update { old ->
            old.copy(
                cells = stable ?: frameCells ?: old.cells,
                frameWidth = observation.frameWidth,
                frameHeight = observation.frameHeight,
                fingertip = observation.fingertip,
                lastMeaning = lastMeaning ?: old.lastMeaning,
                status = status ?: old.status,
                pageReady = old.pageReady || pageReadyEvent,
                fps = smoothedFps,
                detectMs = if (debug.detectorRan) debug.detectMs else old.detectMs,
            )
        }
    }

    private fun updateFps(timestampMs: Long) {
        val last = lastObservationMs
        lastObservationMs = timestampMs
        if (last < 0L) return
        val dt = timestampMs - last
        if (dt <= 0L) return
        val instant = 1000f / dt.toFloat()
        smoothedFps = if (smoothedFps == 0f) instant else smoothedFps * 0.9f + instant * 0.1f
    }

    /** Reads every stable line of the page aloud. */
    fun readPage() {
        val event = synchronized(sessionLock) { session.readPage() }
        _uiState.update { it.copy(status = text(R.string.status_reading_page)) }
        speak(event.text, event.interrupt)
    }

    /** Says the last announced cell again, with its dots. */
    fun repeatLast() {
        val event = synchronized(sessionLock) { session.repeatLast() }
        if (event != null) {
            speak(event.text, event.interrupt)
        } else {
            val message = text(R.string.status_nothing_to_repeat)
            _uiState.update { it.copy(status = message) }
            announce(message)
        }
    }

    /** Forgets the page and starts scanning again. */
    fun rescan() {
        synchronized(sessionLock) { session.reset() }
        highlightedCellId = null
        // The frame processor belongs to the analysis thread, so reset it there.
        analysisExecutor.execute { frameProcessor?.reset() }
        val message = text(R.string.status_rescan)
        _uiState.update {
            it.copy(cells = emptyList(), fingertip = null, lastMeaning = null, pageReady = false, status = message)
        }
        announce(message)
    }

    /** Switches between Explore (finger chooses the cell) and Read (whole page read aloud). */
    fun toggleMode() {
        val newMode = synchronized(sessionLock) {
            session.mode = if (session.mode == ReadingMode.EXPLORE) ReadingMode.READ_PAGE else ReadingMode.EXPLORE
            session.mode
        }
        val message = text(if (newMode == ReadingMode.EXPLORE) R.string.status_mode_explore else R.string.status_mode_read)
        _uiState.update { it.copy(mode = newMode, status = message) }
        if (newMode == ReadingMode.READ_PAGE) {
            // Say the mode briefly, then read the page.
            speak(message, interrupt = true)
            val event = synchronized(sessionLock) { session.readPage() }
            speak(event.text, interrupt = false)
        } else {
            announce(message)
        }
    }

    /** Records whether the phone light should be on; the screen applies it to the camera. */
    fun setTorch(on: Boolean) {
        val message = text(if (on) R.string.status_light_on else R.string.status_light_off)
        _uiState.update { it.copy(torchOn = on, status = message) }
    }

    private fun speak(text: String, interrupt: Boolean) {
        if (text.isBlank()) return
        speech.speak(text, interrupt)
    }

    /**
     * Says a status message. When TalkBack is on, the status text is a live region that TalkBack reads
     * itself, so the app does not speak it a second time.
     */
    private fun announce(message: String) {
        if (isTalkBackOn()) return
        speak(message, interrupt = true)
    }

    private fun isTalkBackOn(): Boolean {
        val manager = getApplication<Application>().getSystemService(Context.ACCESSIBILITY_SERVICE) as? AccessibilityManager
        return manager != null && manager.isEnabled && manager.isTouchExplorationEnabled
    }

    private fun text(@StringRes id: Int, vararg args: Any): String =
        getApplication<Application>().getString(id, *args)

    override fun onCleared() {
        speech.shutdown()
        analysisExecutor.execute {
            try {
                detector?.close()
            } catch (t: Throwable) {
                Log.w(TAG, "Closing the dot detector failed", t)
            }
            try {
                fingerTracker?.close()
            } catch (t: Throwable) {
                Log.w(TAG, "Closing the finger tracker failed", t)
            }
            detector = null
            fingerTracker = null
            frameProcessor = null
        }
        executorService.shutdown()
        super.onCleared()
    }

    private companion object {
        const val TAG = "ReaderViewModel"
    }
}
