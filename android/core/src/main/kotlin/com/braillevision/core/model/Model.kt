package com.braillevision.core.model

/**
 * The raised dots of one Braille cell.
 *
 * Bit (k - 1) is set when dot k is raised. Dots are numbered the standard way:
 *
 *     1 . . 4
 *     2 . . 5
 *     3 . . 6
 *
 * This is the same bit order as Unicode Braille (U+2800 + bits) and as the
 * AngelinaDataset labels, so a pattern converts to either without a table.
 */
@JvmInline
value class DotPattern(val bits: Int) {
    init {
        require(bits in 0..63) { "A 6-dot pattern has bits 0..63, got $bits" }
    }

    /** True when dot [dot] (1..6) is raised. */
    fun has(dot: Int): Boolean {
        require(dot in 1..6) { "Dots are numbered 1..6, got $dot" }
        return bits and (1 shl (dot - 1)) != 0
    }

    /** Raised dot numbers in ascending order, for example [1, 2, 5]. */
    val dots: List<Int> get() = (1..6).filter { has(it) }

    val isEmpty: Boolean get() = bits == 0

    /** The Unicode Braille character for this pattern, for example '⠓' for dots 1-2-5. */
    val unicode: Char get() = (0x2800 + bits).toChar()

    override fun toString(): String = if (isEmpty) "DotPattern(none)" else "DotPattern(${dots.joinToString("")})"

    companion object {
        val EMPTY = DotPattern(0)

        fun of(vararg dots: Int): DotPattern {
            var b = 0
            for (d in dots) {
                require(d in 1..6) { "Dots are numbered 1..6, got $d" }
                b = b or (1 shl (d - 1))
            }
            return DotPattern(b)
        }

        /** Parses a digit string such as "125" into dots 1, 2 and 5. */
        fun parse(digits: String): DotPattern = of(*digits.map { it.digitToInt() }.toIntArray())

        fun fromUnicode(c: Char): DotPattern {
            val v = c.code - 0x2800
            require(v in 0..63) { "Not a 6-dot Unicode Braille character: $c" }
            return DotPattern(v)
        }
    }
}

/** A point in frame pixels. Kept separate from android.graphics.PointF so core has no Android dependency. */
data class Point(val x: Float, val y: Float) {
    fun distanceTo(o: Point): Float {
        val dx = x - o.x
        val dy = y - o.y
        return kotlin.math.sqrt(dx * dx + dy * dy)
    }
}

/** An axis-aligned box in frame pixels. */
data class Box(val left: Float, val top: Float, val right: Float, val bottom: Float) {
    val width: Float get() = right - left
    val height: Float get() = bottom - top
    val center: Point get() = Point((left + right) / 2f, (top + bottom) / 2f)
    fun contains(p: Point): Boolean = p.x in left..right && p.y in top..bottom
    fun expandedBy(dx: Float, dy: Float): Box = Box(left - dx, top - dy, right + dx, bottom + dy)
}

/**
 * One Braille cell found by the dot model in one frame.
 *
 * Coordinates are in pixels of the upright frame ([com.braillevision.core.vision.GrayFrame] after rotation).
 * [cx], [cy] is the centre of the cell's 2 x 3 dot grid; [width], [height] is the size of that grid's box.
 * [dotProbabilities] has 6 entries, the model's probability that dots 1..6 are raised;
 * [pattern] is those probabilities thresholded. [confidence] is the cell-centre score in 0..1.
 */
data class DetectedCell(
    val cx: Float,
    val cy: Float,
    val width: Float,
    val height: Float,
    val pattern: DotPattern,
    val confidence: Float,
    val dotProbabilities: List<Float>,
) {
    init {
        require(dotProbabilities.size == 6) { "dotProbabilities needs 6 entries" }
    }

    val center: Point get() = Point(cx, cy)
    val box: Box get() = Box(cx - width / 2f, cy - height / 2f, cx + width / 2f, cy + height / 2f)
}
