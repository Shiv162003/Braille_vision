package com.braillevision.app.output

import android.content.Context
import android.os.Build
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.util.Log
import com.braillevision.core.reading.HapticKind

/**
 * Plays a short, distinct vibration for each [HapticKind], so the reader can feel what happened without
 * listening:
 *
 * - [HapticKind.NEW_CELL]: one crisp tick (25 ms).
 * - [HapticKind.NEW_LINE]: two ticks.
 * - [HapticKind.NO_CELL]: one soft, longer buzz (60 ms).
 * - [HapticKind.PAGE_READY]: three ticks.
 *
 * Does nothing on devices without a vibrator. Needs the `android.permission.VIBRATE` permission.
 * Safe to call from any thread.
 *
 * @param context any context; the application context is used.
 */
class HapticOutput(context: Context) {

    private val vibrator: Vibrator? = findVibrator(context.applicationContext)

    /** Plays the pattern for [kind], replacing any vibration still playing. */
    fun play(kind: HapticKind) {
        val v = vibrator ?: return
        try {
            if (!v.hasVibrator()) return
            val strong = if (v.hasAmplitudeControl()) STRONG else VibrationEffect.DEFAULT_AMPLITUDE
            val soft = if (v.hasAmplitudeControl()) SOFT else VibrationEffect.DEFAULT_AMPLITUDE
            val effect: VibrationEffect = when (kind) {
                HapticKind.NEW_CELL -> VibrationEffect.createOneShot(25L, strong)
                HapticKind.NEW_LINE -> VibrationEffect.createWaveform(
                    longArrayOf(0L, 25L, 70L, 25L),
                    intArrayOf(0, strong, 0, strong),
                    NO_REPEAT,
                )
                HapticKind.NO_CELL -> VibrationEffect.createOneShot(60L, soft)
                HapticKind.PAGE_READY -> VibrationEffect.createWaveform(
                    longArrayOf(0L, 30L, 70L, 30L, 70L, 30L),
                    intArrayOf(0, strong, 0, strong, 0, strong),
                    NO_REPEAT,
                )
            }
            v.vibrate(effect)
        } catch (e: Exception) {
            // SecurityException without the VIBRATE permission, or a vendor-specific failure.
            Log.w(TAG, "Vibration failed", e)
        }
    }

    private companion object {
        const val TAG = "BrailleVision"
        const val STRONG = 200
        const val SOFT = 70
        const val NO_REPEAT = -1

        fun findVibrator(context: Context): Vibrator? =
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                val manager = context.getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as? VibratorManager
                manager?.defaultVibrator
            } else {
                legacyVibrator(context)
            }

        @Suppress("DEPRECATION")
        fun legacyVibrator(context: Context): Vibrator? =
            context.getSystemService(Context.VIBRATOR_SERVICE) as? Vibrator
    }
}
