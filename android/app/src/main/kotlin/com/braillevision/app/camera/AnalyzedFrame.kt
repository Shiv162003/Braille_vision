package com.braillevision.app.camera

import android.graphics.Bitmap
import com.braillevision.core.vision.GrayFrame

/**
 * One analysed camera frame.
 *
 * [gray] is the upright Y (luminance) plane: the camera image rotated by the camera's
 * `rotationDegrees`, so "up" in the frame is "up" on the phone held in portrait. [rgb] is the same
 * upright picture in colour (ARGB_8888), the size of [gray]. It is built on first access, because only
 * the finger tracker needs it, and it is only valid inside the `onFrame` callback: the camera's
 * ImageProxy is closed when the callback returns.
 *
 * @property gray upright luminance image, packed (`rowStride == width`).
 * @property timestampMs frame time in milliseconds (camera sensor clock).
 */
class AnalyzedFrame(val gray: GrayFrame, val timestampMs: Long, rgbProvider: () -> Bitmap) {
    private val rgbLazy: Lazy<Bitmap> = lazy(rgbProvider)

    /** The upright colour picture, built on first access. Only valid inside the `onFrame` callback. */
    val rgb: Bitmap
        get() = rgbLazy.value

    /** True when [rgb] has already been built for this frame. */
    val isRgbBuilt: Boolean
        get() = rgbLazy.isInitialized()
}
