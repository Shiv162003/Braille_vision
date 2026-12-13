package com.braillevision.app.ml

import android.content.Context
import android.os.SystemClock
import android.util.Log
import com.braillevision.core.model.Box
import com.braillevision.core.model.DetectedCell
import com.braillevision.core.vision.CellMerger
import com.braillevision.core.vision.FramePreprocessor
import com.braillevision.core.vision.GrayFrame
import com.braillevision.core.vision.ModelOutputDecoder
import com.braillevision.core.vision.ModelSpec
import com.braillevision.core.vision.TilePlanner
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import java.io.Closeable
import java.io.FileInputStream
import java.io.IOException
import java.nio.Buffer
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.channels.FileChannel

/**
 * Finds Braille cells in a grayscale frame with the on-device dot model (`braille_dots.tflite`).
 *
 * One call to [detect] covers the frame (or a region of it) with square tiles at the given scale
 * ([TilePlanner]), resizes each tile into the model input ([FramePreprocessor]), runs the TensorFlow Lite
 * [Interpreter] (XNNPACK, [numThreads] threads), decodes the output into cells ([ModelOutputDecoder]) and
 * removes duplicates where tiles overlap ([CellMerger]).
 *
 * Input and output buffers are allocated once and reused. Not meant to be shared between threads: call
 * [detect] from one thread (the camera analysis thread). [close] may be called from any thread.
 *
 * @param context used to read the model from the app's assets (stored uncompressed).
 * @param modelAsset asset file name of the model.
 * @param numThreads CPU threads for the interpreter.
 * @throws IllegalStateException when the model is missing or its tensors do not match [ModelSpec].
 */
class DotDetector(
    context: Context,
    modelAsset: String = DEFAULT_MODEL_ASSET,
    numThreads: Int = 4,
) : Closeable {

    private val interpreter: Interpreter

    private val planner = TilePlanner()
    private val preprocessor = FramePreprocessor()
    private val decoder = ModelOutputDecoder()
    private val merger = CellMerger()

    private val inputSize = ModelSpec.INPUT_SIZE
    private val outputCount = ModelSpec.OUTPUT_SIZE * ModelSpec.OUTPUT_SIZE * ModelSpec.CHANNELS

    private val inputFloats = FloatArray(inputSize * inputSize)
    private val inputBuffer: ByteBuffer =
        ByteBuffer.allocateDirect(inputSize * inputSize * BYTES_PER_FLOAT).order(ByteOrder.nativeOrder())
    private val inputView: FloatBuffer = inputBuffer.asFloatBuffer()

    private val outputFloats = FloatArray(outputCount)
    private val outputBuffer: ByteBuffer =
        ByteBuffer.allocateDirect(outputCount * BYTES_PER_FLOAT).order(ByteOrder.nativeOrder())
    private val outputView: FloatBuffer = outputBuffer.asFloatBuffer()

    private val lock = Any()
    private var closed = false

    /** Wall time in ms of the model runs (all tiles together) in the last [detect] call. */
    @Volatile
    var lastInferenceMs: Long = 0L
        private set

    /** Number of tiles used in the last [detect] call. */
    @Volatile
    var lastTileCount: Int = 0
        private set

    init {
        val model = loadModel(context.applicationContext, modelAsset)
        val options = Interpreter.Options().setNumThreads(numThreads)
        val created = try {
            Interpreter(model, options)
        } catch (e: Exception) {
            throw IllegalStateException("Could not load the Braille dot model '$modelAsset': ${e.message}", e)
        }
        try {
            validateTensors(created)
        } catch (e: IllegalStateException) {
            created.close()
            throw e
        }
        interpreter = created
        Log.i(TAG, "Dot model '$modelAsset' loaded with $numThreads threads")
    }

    /**
     * Finds the Braille cells in [frame] (upright frame pixels).
     *
     * @param scale model input pixels per frame pixel (see `ScaleController`).
     * @param roi region of the frame to search, or null for the whole frame.
     * @return cells in frame pixels, duplicates removed, sorted by confidence (highest first).
     *   Empty after [close].
     */
    fun detect(frame: GrayFrame, scale: Float, roi: Box? = null): List<DetectedCell> {
        synchronized(lock) {
            if (closed) return emptyList()
            val tiles = planner.plan(frame.width, frame.height, scale, roi)
            val found = ArrayList<DetectedCell>()
            var inferenceNanos = 0L
            for (tile in tiles) {
                preprocessor.fill(frame, tile, inputFloats)
                rewind(inputView)
                inputView.put(inputFloats)
                rewind(inputBuffer)
                rewind(outputBuffer)

                val start = SystemClock.elapsedRealtimeNanos()
                interpreter.run(inputBuffer, outputBuffer)
                inferenceNanos += SystemClock.elapsedRealtimeNanos() - start

                rewind(outputView)
                outputView.get(outputFloats)
                found.addAll(decoder.decode(outputFloats, tile))
            }
            lastInferenceMs = inferenceNanos / NANOS_PER_MILLI
            lastTileCount = tiles.size
            return merger.merge(found)
        }
    }

    /** Releases the interpreter. Later [detect] calls return an empty list. */
    override fun close() {
        synchronized(lock) {
            if (closed) return
            closed = true
            interpreter.close()
        }
    }

    private fun validateTensors(interpreter: Interpreter) {
        val expectedIn = intArrayOf(1, ModelSpec.INPUT_SIZE, ModelSpec.INPUT_SIZE, 1)
        val expectedOut = intArrayOf(1, ModelSpec.OUTPUT_SIZE, ModelSpec.OUTPUT_SIZE, ModelSpec.CHANNELS)
        val input = interpreter.getInputTensor(0)
        val output = interpreter.getOutputTensor(0)
        val inShape: IntArray = input.shape()
        val outShape: IntArray = output.shape()
        check(inShape.contentEquals(expectedIn)) {
            "Dot model input shape is ${inShape.contentToString()}, expected ${expectedIn.contentToString()}"
        }
        check(outShape.contentEquals(expectedOut)) {
            "Dot model output shape is ${outShape.contentToString()}, expected ${expectedOut.contentToString()}"
        }
        check(input.dataType() == DataType.FLOAT32) {
            "Dot model input type is ${input.dataType()}, expected FLOAT32"
        }
        check(output.dataType() == DataType.FLOAT32) {
            "Dot model output type is ${output.dataType()}, expected FLOAT32"
        }
    }

    /** Constants and a safe factory for [DotDetector]. */
    companion object {
        private const val TAG = "BrailleVision"
        private const val BYTES_PER_FLOAT = 4
        private const val NANOS_PER_MILLI = 1_000_000L

        /** Default asset name of the dot model. */
        const val DEFAULT_MODEL_ASSET = "braille_dots.tflite"

        /**
         * Rewinds through the [Buffer] type so the call binds to `Buffer.rewind()`, which exists on every
         * Android version (the covariant `FloatBuffer.rewind()` / `ByteBuffer.rewind()` overrides do not).
         */
        private fun rewind(buffer: Buffer) {
            buffer.rewind()
        }

        /** Like the constructor, but returns null (and logs why) when the model cannot be loaded. */
        fun createOrNull(
            context: Context,
            modelAsset: String = DEFAULT_MODEL_ASSET,
            numThreads: Int = 4,
        ): DotDetector? = try {
            DotDetector(context, modelAsset, numThreads)
        } catch (e: Exception) {
            Log.e(TAG, "Dot detector unavailable", e)
            null
        }

        /**
         * Memory-maps the model from assets. Falls back to reading it into a direct buffer when the
         * asset is stored compressed (openFd then fails).
         */
        private fun loadModel(context: Context, asset: String): ByteBuffer {
            try {
                context.assets.openFd(asset).use { fd ->
                    FileInputStream(fd.fileDescriptor).use { stream ->
                        return stream.channel.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.declaredLength)
                    }
                }
            } catch (e: IOException) {
                Log.w(TAG, "Could not memory-map '$asset' (${e.message}); reading it instead")
            }
            val bytes: ByteArray = try {
                context.assets.open(asset).use { it.readBytes() }
            } catch (e: IOException) {
                throw IllegalStateException(
                    "The Braille dot model '$asset' is missing from the app's assets. " +
                        "Put it in android/app/src/main/assets/ (see ml/README).",
                    e,
                )
            }
            val buffer = ByteBuffer.allocateDirect(bytes.size).order(ByteOrder.nativeOrder())
            buffer.put(bytes)
            rewind(buffer)
            return buffer
        }
    }
}
