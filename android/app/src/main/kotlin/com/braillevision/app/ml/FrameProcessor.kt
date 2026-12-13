package com.braillevision.app.ml

import android.util.Log
import com.braillevision.app.camera.AnalyzedFrame
import com.braillevision.core.model.DetectedCell
import com.braillevision.core.model.Point
import com.braillevision.core.reading.FrameObservation
import com.braillevision.core.vision.ScaleController

/**
 * Timing and state of one processed frame, for the debug overlay and fps display.
 *
 * @property detectMs time spent in the dot detector (0 when it did not run).
 * @property fingerMs time spent finding the fingertip (0 without a finger tracker).
 * @property scale tile scale used, model pixels per frame pixel.
 * @property detectorRan true when the dot detector ran on this frame.
 */
data class FrameDebug(val detectMs: Long, val fingerMs: Long, val scale: Float, val detectorRan: Boolean)

/**
 * Turns each [AnalyzedFrame] into a [FrameObservation] and hands it to [onObservation].
 *
 * Per frame: the fingertip is tracked every frame (when a [FingerTracker] is available). The dot
 * detector runs on every frame until the page map is ready ([mapReady]), then only on every
 * [DETECT_EVERY_N_FRAMES]th frame or whenever no finger is found, since a finger covers the dots it is
 * on and the saved map is used instead. A [ScaleController] keeps cells at the size the model expects.
 *
 * [process] runs on the camera analysis thread and never touches the UI thread. Any error in one frame
 * is logged and that frame is skipped, so the analysis thread keeps running.
 *
 * @param detector the dot model.
 * @param fingerTracker the hand model, or null to run without finger tracking.
 * @param onObservation called on the analysis thread with each frame's observation and timings.
 */
class FrameProcessor(
    private val detector: DotDetector,
    private val fingerTracker: FingerTracker?,
    private val onObservation: (FrameObservation, FrameDebug) -> Unit,
) {
    /** Set by the view model after PageReady; detection then runs less often. */
    @Volatile
    var mapReady: Boolean = false

    private val scaleController = ScaleController()
    private var frameCount = 0L

    @Volatile
    private var resetRequested = false

    /** Processes one frame. Call on the analysis thread only. */
    fun process(frame: AnalyzedFrame) {
        try {
            if (resetRequested) {
                resetRequested = false
                scaleController.reset()
                frameCount = 0L
            }
            frameCount++
            val gray = frame.gray

            var fingertip: Point? = null
            var fingerMs = 0L
            val tracker = fingerTracker
            if (tracker != null) {
                val start = System.nanoTime()
                try {
                    val bitmap = frame.rgb
                    val tip = tracker.track(bitmap, frame.timestampMs)
                    fingertip = if (tip != null) {
                        toFramePixels(tip, bitmap.width, bitmap.height, gray.width, gray.height)
                    } else {
                        null
                    }
                } catch (e: Exception) {
                    // No colour picture this frame: carry on without a fingertip.
                    Log.w(TAG, "Finger tracking skipped for this frame", e)
                }
                fingerMs = (System.nanoTime() - start) / NANOS_PER_MILLI
            }

            val runDetector = !mapReady || fingertip == null || frameCount % DETECT_EVERY_N_FRAMES == 0L
            val scale = scaleController.scale
            var cells: List<DetectedCell>? = null
            var detectMs = 0L
            if (runDetector) {
                val start = System.nanoTime()
                val found = detector.detect(gray, scale)
                detectMs = (System.nanoTime() - start) / NANOS_PER_MILLI
                scaleController.update(found)
                cells = found
            }

            val observation = FrameObservation(
                timestampMs = frame.timestampMs,
                frameWidth = gray.width,
                frameHeight = gray.height,
                meanLuma = gray.meanLuma(),
                cells = cells,
                fingertip = fingertip,
            )
            onObservation(observation, FrameDebug(detectMs, fingerMs, scale, runDetector))
        } catch (e: Exception) {
            Log.e(TAG, "Processing a frame failed; skipping it", e)
        }
    }

    /** Back to the initial scale (1.0) and full-rate detection. Safe from any thread. */
    fun reset() {
        mapReady = false
        resetRequested = true
    }

    /** Converts a point in bitmap pixels to gray-frame pixels (they are normally the same size). */
    private fun toFramePixels(p: Point, bitmapWidth: Int, bitmapHeight: Int, frameWidth: Int, frameHeight: Int): Point {
        if (bitmapWidth == frameWidth && bitmapHeight == frameHeight) return p
        if (bitmapWidth <= 0 || bitmapHeight <= 0) return p
        return Point(
            p.x * frameWidth.toFloat() / bitmapWidth.toFloat(),
            p.y * frameHeight.toFloat() / bitmapHeight.toFloat(),
        )
    }

    private companion object {
        const val TAG = "BrailleVision"
        const val NANOS_PER_MILLI = 1_000_000L

        /** Once the map is ready and a finger is present, detect on every Nth frame. */
        const val DETECT_EVERY_N_FRAMES = 6L
    }
}
