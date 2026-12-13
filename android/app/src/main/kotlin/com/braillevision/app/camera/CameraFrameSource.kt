package com.braillevision.app.camera

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.util.Log
import android.util.Size
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.UseCase
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import com.braillevision.core.vision.GrayFrame
import java.util.concurrent.Executor

/**
 * Runs the back camera with CameraX: a [Preview] shown in a [PreviewView] and an [ImageAnalysis] stream
 * of YUV_420_888 frames at about 1280 x 960 (4:3), keeping only the latest frame.
 *
 * Every analysed frame is turned into an [AnalyzedFrame] (upright Y plane, lazily built upright RGB
 * bitmap, timestamp in ms) and handed to [onFrame] on [analysisExecutor]. The ImageProxy is closed when
 * [onFrame] returns, even if it throws, so one bad frame never stalls the stream.
 *
 * [bind], [unbind] must be called on the main thread. [setTorch] may be called from any thread.
 *
 * @param context any context; the application context is kept.
 * @param lifecycleOwner the camera runs while this owner is at least STARTED.
 * @param analysisExecutor single-thread executor that runs [onFrame].
 * @param onFrame called once per analysed frame, on [analysisExecutor].
 */
class CameraFrameSource(
    context: Context,
    private val lifecycleOwner: LifecycleOwner,
    private val analysisExecutor: Executor,
    private val onFrame: (AnalyzedFrame) -> Unit,
) {
    private val appContext: Context = context.applicationContext
    private val mainExecutor: Executor = ContextCompat.getMainExecutor(appContext)

    private var cameraProvider: ProcessCameraProvider? = null
    private var preview: Preview? = null
    private var analysis: ImageAnalysis? = null

    @Volatile
    private var camera: Camera? = null

    @Volatile
    private var torchWanted: Boolean = false

    @Volatile
    private var unbindRequested: Boolean = false

    /** Reused buffer for the raw Y plane; only touched on the analysis executor. */
    private var lumaScratch: ByteArray = ByteArray(0)

    /** True when the bound camera has a flash unit that can be used as a torch. False before binding. */
    val hasTorch: Boolean
        get() = camera?.cameraInfo?.hasFlashUnit() ?: false

    /**
     * Starts the camera: gets the [ProcessCameraProvider], then binds the preview (into [previewView]) and
     * the analysis stream to the lifecycle owner. Main thread only. Calling it again rebinds.
     */
    fun bind(previewView: PreviewView) {
        unbindRequested = false
        val future = ProcessCameraProvider.getInstance(appContext)
        future.addListener({
            if (unbindRequested) return@addListener
            val provider: ProcessCameraProvider = try {
                future.get()
            } catch (e: Exception) {
                Log.e(TAG, "Could not get the camera provider", e)
                return@addListener
            }
            cameraProvider = provider
            bindUseCases(provider, previewView)
        }, mainExecutor)
    }

    /** Turns the torch on or off. Remembered and applied again after the next bind. */
    fun setTorch(on: Boolean) {
        torchWanted = on
        val cam = camera ?: return
        if (!cam.cameraInfo.hasFlashUnit()) {
            Log.w(TAG, "This camera has no flash unit; torch request ignored")
            return
        }
        cam.cameraControl.enableTorch(on)
    }

    /** Stops the camera and the analysis stream. Main thread only. */
    fun unbind() {
        unbindRequested = true
        analysis?.clearAnalyzer()
        val provider = cameraProvider
        val useCases: List<UseCase> = listOfNotNull(preview, analysis)
        if (provider != null && useCases.isNotEmpty()) {
            try {
                provider.unbind(*useCases.toTypedArray())
            } catch (e: Exception) {
                Log.w(TAG, "Unbinding the camera failed", e)
            }
        }
        preview = null
        analysis = null
        camera = null
    }

    private fun bindUseCases(provider: ProcessCameraProvider, previewView: PreviewView) {
        val previewSelector = ResolutionSelector.Builder()
            .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
            .build()
        val analysisSelector = ResolutionSelector.Builder()
            .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
            .setResolutionStrategy(
                ResolutionStrategy(
                    Size(TARGET_WIDTH, TARGET_HEIGHT),
                    ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER,
                ),
            )
            .build()

        val newPreview = Preview.Builder()
            .setResolutionSelector(previewSelector)
            .build()
        newPreview.setSurfaceProvider(previewView.surfaceProvider)

        val newAnalysis = ImageAnalysis.Builder()
            .setResolutionSelector(analysisSelector)
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_YUV_420_888)
            .build()
        newAnalysis.setAnalyzer(analysisExecutor) { image: ImageProxy -> analyze(image) }

        try {
            provider.unbindAll()
            val boundCamera: Camera = provider.bindToLifecycle(
                lifecycleOwner,
                CameraSelector.DEFAULT_BACK_CAMERA,
                newPreview,
                newAnalysis,
            )
            preview = newPreview
            analysis = newAnalysis
            camera = boundCamera
            if (torchWanted && boundCamera.cameraInfo.hasFlashUnit()) {
                boundCamera.cameraControl.enableTorch(true)
            }
            Log.i(TAG, "Camera bound; flash unit: ${boundCamera.cameraInfo.hasFlashUnit()}")
        } catch (e: Exception) {
            Log.e(TAG, "Binding the camera failed", e)
            newAnalysis.clearAnalyzer()
        }
    }

    /** Runs on [analysisExecutor] for each frame. Always closes [image]. */
    private fun analyze(image: ImageProxy) {
        try {
            val rotation = image.imageInfo.rotationDegrees
            val timestampMs = image.imageInfo.timestamp / NANOS_PER_MILLI
            val raw = copyLuma(image)
            // rotated() always returns a new packed copy, so lumaScratch can be reused next frame.
            val upright = raw.rotated(rotation)
            val frame = AnalyzedFrame(upright, timestampMs) { uprightBitmap(image, rotation) }
            onFrame(frame)
        } catch (e: Exception) {
            Log.e(TAG, "Frame analysis failed; skipping this frame", e)
        } finally {
            image.close()
        }
    }

    /** Copies the Y plane of [image] into a [GrayFrame] (camera orientation, not yet rotated). */
    private fun copyLuma(image: ImageProxy): GrayFrame {
        val width = image.width
        val height = image.height
        val plane = image.planes[0]
        val rowStride = plane.rowStride
        val pixelStride = plane.pixelStride
        val buffer = plane.buffer.duplicate()
        val base = buffer.position()

        if (pixelStride == 1 && rowStride >= width) {
            val needed = (height - 1) * rowStride + width
            val available = buffer.remaining()
            check(available >= needed) { "Y plane has $available bytes, needs $needed" }
            val length = minOf(available, height * rowStride)
            if (lumaScratch.size < length) lumaScratch = ByteArray(length)
            buffer.get(lumaScratch, 0, length)
            return GrayFrame(width, height, lumaScratch, rowStride)
        }

        // General case: pack pixel by pixel.
        val packedSize = width * height
        if (lumaScratch.size < packedSize) lumaScratch = ByteArray(packedSize)
        val out = lumaScratch
        for (y in 0 until height) {
            val rowStart = base + y * rowStride
            val outRow = y * width
            for (x in 0 until width) {
                out[outRow + x] = buffer.get(rowStart + x * pixelStride)
            }
        }
        return GrayFrame(width, height, out, width)
    }

    /** The frame as an ARGB_8888 bitmap, rotated upright. Only valid while [image] is open. */
    private fun uprightBitmap(image: ImageProxy, rotationDegrees: Int): Bitmap {
        val bitmap = image.toBitmap()
        val normalized = ((rotationDegrees % 360) + 360) % 360
        if (normalized == 0) return bitmap
        val matrix = Matrix()
        matrix.postRotate(normalized.toFloat())
        val rotated = Bitmap.createBitmap(bitmap, 0, 0, bitmap.width, bitmap.height, matrix, true)
        if (rotated !== bitmap) bitmap.recycle()
        return rotated
    }

    private companion object {
        const val TAG = "BrailleVision"
        const val TARGET_WIDTH = 1280
        const val TARGET_HEIGHT = 960
        const val NANOS_PER_MILLI = 1_000_000L
    }
}
