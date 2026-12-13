package com.braillevision.core.vision

/** Fixed facts about the Braille dot model's input and output, from "The ML model contract". */
object ModelSpec {
    /** Model input is INPUT_SIZE x INPUT_SIZE grayscale pixels. */
    const val INPUT_SIZE = 320

    /** Input pixels per output pixel along each axis. */
    const val OUTPUT_STRIDE = 4

    /** Model output is OUTPUT_SIZE x OUTPUT_SIZE pixels. */
    const val OUTPUT_SIZE = 80

    /** Channels per output pixel: heatmap, 6 dots, width, height. */
    const val CHANNELS = 9

    /** Channels 7 and 8 hold cell width/height in input pixels divided by this. */
    const val SIZE_SCALE = 64f

    /** Default minimum channel-0 value for a cell-centre peak. */
    const val CENTER_THRESHOLD = 0.35f

    /** Default minimum dot probability for a dot to count as raised. */
    const val DOT_THRESHOLD = 0.5f
}
