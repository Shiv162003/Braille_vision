package com.braillevision.core.vision

import com.braillevision.core.model.Point

/**
 * One square region of the frame that is resized to the model input.
 *
 * @property x left edge of the region in frame pixels.
 * @property y top edge of the region in frame pixels.
 * @property sourceSize side of the region in frame pixels.
 * @property inputSize side of the model input in pixels.
 */
data class Tile(val x: Float, val y: Float, val sourceSize: Float, val inputSize: Int = ModelSpec.INPUT_SIZE) {
    init {
        require(sourceSize > 0f) { "sourceSize must be positive, got $sourceSize" }
        require(inputSize > 0) { "inputSize must be positive, got $inputSize" }
    }

    /** Model input pixels per frame pixel. */
    val scale: Float get() = inputSize / sourceSize

    /** Converts a point in model input pixels to frame pixels. */
    fun toFrame(inputX: Float, inputY: Float): Point = Point(x + inputX / scale, y + inputY / scale)
}
