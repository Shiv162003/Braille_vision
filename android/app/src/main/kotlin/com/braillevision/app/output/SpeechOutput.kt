package com.braillevision.app.output

import android.content.Context
import android.speech.tts.TextToSpeech
import android.util.Log
import java.util.Locale

/**
 * Speaks text aloud with Android's [TextToSpeech] engine.
 *
 * The engine starts asynchronously. Text spoken before it is ready is kept (only the latest request)
 * and spoken as soon as it is. The language follows the Braille table's locale ([setLocale]); speech
 * is slightly faster than normal (rate 1.1).
 *
 * Safe to call from any thread.
 *
 * @param context any context; the application context is kept.
 * @param onReady called (on the main thread) once the engine is ready.
 */
class SpeechOutput(context: Context, private val onReady: () -> Unit = {}) {

    private val lock = Any()
    private var ready = false
    private var shutDown = false
    private var pendingText: String? = null
    private var pendingInterrupt = false
    private var localeTag: String? = null
    private var utteranceCounter = 0L

    private val tts: TextToSpeech = TextToSpeech(context.applicationContext) { status -> onInit(status) }

    /** Sets the speech language from a BCP 47 tag such as "en-US". Applied now or once the engine is ready. */
    fun setLocale(tag: String) {
        synchronized(lock) {
            localeTag = tag
            if (ready) applyLocale(tag)
        }
    }

    /**
     * Speaks [text]. With [interrupt] anything still being spoken is cut off first; otherwise the text is
     * queued after it.
     */
    fun speak(text: String, interrupt: Boolean) {
        if (text.isBlank()) return
        synchronized(lock) {
            if (shutDown) return
            if (!ready) {
                pendingText = text
                pendingInterrupt = interrupt
                return
            }
            speakNow(text, interrupt)
        }
    }

    /** Stops speaking now and drops anything waiting. */
    fun stop() {
        synchronized(lock) {
            pendingText = null
            if (ready) tts.stop()
        }
    }

    /** Releases the engine. The object cannot speak afterwards. */
    fun shutdown() {
        synchronized(lock) {
            if (shutDown) return
            shutDown = true
            pendingText = null
            try {
                tts.stop()
                tts.shutdown()
            } catch (e: Exception) {
                Log.w(TAG, "TextToSpeech shutdown failed", e)
            }
            ready = false
        }
    }

    private fun onInit(status: Int) {
        var becameReady = false
        synchronized(lock) {
            if (shutDown) return
            if (status != TextToSpeech.SUCCESS) {
                Log.e(TAG, "TextToSpeech failed to start (status $status)")
                return
            }
            ready = true
            tts.setSpeechRate(SPEECH_RATE)
            localeTag?.let { applyLocale(it) }
            val text = pendingText
            pendingText = null
            if (text != null) speakNow(text, pendingInterrupt)
            becameReady = true
        }
        if (becameReady) onReady()
    }

    /** Caller holds [lock] and the engine is ready. */
    private fun applyLocale(tag: String) {
        val locale = Locale.forLanguageTag(tag)
        val result = tts.setLanguage(locale)
        if (result == TextToSpeech.LANG_MISSING_DATA || result == TextToSpeech.LANG_NOT_SUPPORTED) {
            Log.w(TAG, "TextToSpeech has no voice for '$tag' (result $result); keeping the current voice")
        }
    }

    /** Caller holds [lock] and the engine is ready. */
    private fun speakNow(text: String, interrupt: Boolean) {
        val mode = if (interrupt) TextToSpeech.QUEUE_FLUSH else TextToSpeech.QUEUE_ADD
        utteranceCounter++
        val result = tts.speak(text, mode, null, "bv-$utteranceCounter")
        if (result != TextToSpeech.SUCCESS) {
            Log.w(TAG, "TextToSpeech could not queue an utterance (result $result)")
        }
    }

    private companion object {
        const val TAG = "BrailleVision"
        const val SPEECH_RATE = 1.1f
    }
}
