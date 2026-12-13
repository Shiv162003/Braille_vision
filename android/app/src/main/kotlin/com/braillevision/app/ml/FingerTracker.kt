package com.braillevision.app.ml

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import com.braillevision.core.model.Point
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.framework.image.MPImage
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarkerResult
import java.io.Closeable
import java.io.IOException

/**
 * Finds the reader's index fingertip with MediaPipe's Hand Landmarker (`hand_landmarker.task`, video
 * mode, one hand).
 *
 * [track] returns landmark 8 (index finger tip) in pixels of the bitmap it was given, which is the
 * upright frame. Create it with [createOrNull]; the app keeps working without finger tracking when the
 * model is missing.
 *
 * Call [track] from one thread (the camera analysis thread). [close] may be called from any thread.
 */
class FingerTracker private constructor(
    private val landmarker: HandLandmarker,
) : Closeable {

    private val lock = Any()
    private var closed = false
    private var lastTimestampMs = Long.MIN_VALUE

    /** Wall time in ms of the last [track] call. */
    @Volatile
    var lastTrackMs: Long = 0L
        private set

    /**
     * Finds the index fingertip in [bitmap] (ARGB_8888, upright).
     *
     * @param timestampMs frame time; MediaPipe needs strictly increasing times, so a time that is not
     *   after the previous one is moved to just after it.
     * @return the fingertip in bitmap pixels, or null when no hand is found, after [close], or on error.
     */
    fun track(bitmap: Bitmap, timestampMs: Long): Point? {
        synchronized(lock) {
            if (closed) return null
            val ts = if (timestampMs > lastTimestampMs) timestampMs else lastTimestampMs + 1
            lastTimestampMs = ts
            val start = System.nanoTime()
            try {
                val image: MPImage = BitmapImageBuilder(bitmap).build()
                // The MPImage is not closed: closing a bitmap-backed MPImage recycles the caller's bitmap.
                val result: HandLandmarkerResult = landmarker.detectForVideo(image, ts)
                val hands = result.landmarks()
                if (hands.isEmpty()) return null
                val hand = hands[0]
                if (hand.size <= INDEX_FINGER_TIP) return null
                val tip = hand[INDEX_FINGER_TIP]
                return Point(tip.x() * bitmap.width, tip.y() * bitmap.height)
            } catch (e: Exception) {
                Log.w(TAG, "Hand tracking failed on this frame", e)
                return null
            } finally {
                lastTrackMs = (System.nanoTime() - start) / NANOS_PER_MILLI
            }
        }
    }

    /** Releases MediaPipe's resources. Later [track] calls return null. */
    override fun close() {
        synchronized(lock) {
            if (closed) return
            closed = true
            try {
                landmarker.close()
            } catch (e: Exception) {
                Log.w(TAG, "Closing the hand landmarker failed", e)
            }
        }
    }

    /** Factory for [FingerTracker]. */
    companion object {
        private const val TAG = "BrailleVision"
        private const val NANOS_PER_MILLI = 1_000_000L

        /** MediaPipe hand landmark index of the index finger tip. */
        const val INDEX_FINGER_TIP = 8

        /** Default asset name of the hand landmarker model bundle. */
        const val DEFAULT_MODEL_ASSET = "hand_landmarker.task"

        private const val MIN_CONFIDENCE = 0.5f

        /**
         * Creates the tracker, or returns null (and logs why) when [modelAsset] is not in the app's assets
         * or MediaPipe cannot start.
         */
        fun createOrNull(context: Context, modelAsset: String = DEFAULT_MODEL_ASSET): FingerTracker? {
            val appContext = context.applicationContext
            try {
                appContext.assets.open(modelAsset).close()
            } catch (e: IOException) {
                Log.w(TAG, "Hand landmarker model '$modelAsset' is not in the assets; finger tracking is off")
                return null
            }
            return try {
                val baseOptions = BaseOptions.builder()
                    .setModelAssetPath(modelAsset)
                    .build()
                val options = HandLandmarker.HandLandmarkerOptions.builder()
                    .setBaseOptions(baseOptions)
                    .setRunningMode(RunningMode.VIDEO)
                    .setNumHands(1)
                    .setMinHandDetectionConfidence(MIN_CONFIDENCE)
                    .setMinHandPresenceConfidence(MIN_CONFIDENCE)
                    .setMinTrackingConfidence(MIN_CONFIDENCE)
                    .build()
                val landmarker = HandLandmarker.createFromOptions(appContext, options)
                Log.i(TAG, "Hand landmarker '$modelAsset' loaded")
                FingerTracker(landmarker)
            } catch (e: Exception) {
                Log.e(TAG, "Could not start the hand landmarker; finger tracking is off", e)
                null
            } catch (e: UnsatisfiedLinkError) {
                Log.e(TAG, "MediaPipe native library missing; finger tracking is off", e)
                null
            }
        }
    }
}
