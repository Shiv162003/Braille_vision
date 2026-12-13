package com.braillevision.app.ui

import androidx.compose.foundation.Canvas
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.semantics.clearAndSetSemantics
import com.braillevision.core.model.Point
import kotlin.math.min

/**
 * Maps upright frame pixels to view pixels the way `PreviewView.ScaleType.FIT_CENTER` does: the whole
 * frame is scaled by the same factor on both axes so it just fits, and centred.
 */
class FitCenterTransform(val scale: Float, val offsetX: Float, val offsetY: Float) {
    /** View x for frame x. */
    fun x(frameX: Float): Float = offsetX + frameX * scale

    /** View y for frame y. */
    fun y(frameY: Float): Float = offsetY + frameY * scale

    /** View position of a frame point. */
    fun map(p: Point): Offset = Offset(x(p.x), y(p.y))

    companion object {
        /** The transform for a frame of [frameWidth] x [frameHeight] shown in a view of [viewWidth] x [viewHeight]. */
        fun of(viewWidth: Float, viewHeight: Float, frameWidth: Int, frameHeight: Int): FitCenterTransform {
            if (frameWidth <= 0 || frameHeight <= 0 || viewWidth <= 0f || viewHeight <= 0f) {
                return FitCenterTransform(0f, 0f, 0f)
            }
            val scale = min(viewWidth / frameWidth, viewHeight / frameHeight)
            val offsetX = (viewWidth - frameWidth * scale) / 2f
            val offsetY = (viewHeight - frameHeight * scale) / 2f
            return FitCenterTransform(scale, offsetX, offsetY)
        }
    }
}

private val CellOutline = Color(0xFF00E5FF)
private val HighlightOutline = Color(0xFFFFD600)
private val RaisedDot = Color(0xFFFFFFFF)
private val FlatDot = Color(0x66FFFFFF)
private val FingertipColor = Color(0xFFFF40FF)

/**
 * Draws what the app sees on top of the camera preview: each cell's box, its raised dots at the standard
 * 2 x 3 positions, the cell under the finger highlighted, and the fingertip. Purely visual, so it is
 * hidden from TalkBack.
 *
 * @param cells cells in upright frame pixels.
 * @param frameWidth width of the upright frame those pixels belong to.
 * @param frameHeight height of that frame.
 * @param fingertip index fingertip in upright frame pixels, or null.
 */
@Composable
fun OverlayCanvas(
    cells: List<OverlayCell>,
    frameWidth: Int,
    frameHeight: Int,
    fingertip: Point?,
    modifier: Modifier = Modifier,
) {
    Canvas(modifier = modifier.clearAndSetSemantics { }) {
        if (frameWidth <= 0 || frameHeight <= 0) return@Canvas
        val t = FitCenterTransform.of(size.width, size.height, frameWidth, frameHeight)
        if (t.scale <= 0f) return@Canvas
        val thin = 1.5f * density
        val thick = 4f * density

        for (overlay in cells) {
            val cell = overlay.cell
            val left = t.x(cell.cx - cell.width / 2f)
            val top = t.y(cell.cy - cell.height / 2f)
            val w = cell.width * t.scale
            val h = cell.height * t.scale
            if (w <= 0f || h <= 0f) continue

            drawRect(
                color = if (overlay.highlighted) HighlightOutline else CellOutline,
                topLeft = Offset(left, top),
                size = Size(w, h),
                style = Stroke(width = if (overlay.highlighted) thick else thin),
            )

            // Dots 1, 2, 3 down the left column, 4, 5, 6 down the right.
            val radius = min(w / 2f, h / 3f) * 0.3f
            for (dot in 1..6) {
                val column = if (dot <= 3) 0 else 1
                val row = (dot - 1) % 3
                val center = Offset(left + w * (0.25f + 0.5f * column), top + h * (1f / 6f + row / 3f))
                if (cell.pattern.has(dot)) {
                    drawCircle(color = RaisedDot, radius = radius, center = center)
                } else {
                    drawCircle(color = FlatDot, radius = radius * 0.5f, center = center, style = Stroke(width = thin))
                }
            }
        }

        if (fingertip != null) {
            val c = t.map(fingertip)
            drawCircle(color = FingertipColor, radius = 14f * density, center = c, style = Stroke(width = thick))
            drawCircle(color = FingertipColor, radius = 4f * density, center = c)
        }
    }
}
