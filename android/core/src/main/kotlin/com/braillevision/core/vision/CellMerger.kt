package com.braillevision.core.vision

import com.braillevision.core.model.DetectedCell
import kotlin.math.min

/**
 * Removes duplicate cells found by overlapping tiles (non-maximum suppression).
 *
 * @property distanceFactor two cells are duplicates when their centres are closer than
 *   `distanceFactor * min(width1, width2)`.
 */
class CellMerger(val distanceFactor: Float = 0.5f) {
    /**
     * Keeps, among each group of duplicates, the cell with the highest confidence (on equal confidence,
     * the one that comes first in [cells]). Output is sorted by confidence, highest first.
     */
    fun merge(cells: List<DetectedCell>): List<DetectedCell> {
        if (cells.size <= 1) return cells.toList()
        val sorted = cells.sortedByDescending { it.confidence } // stable
        val kept = ArrayList<DetectedCell>(sorted.size)
        for (cell in sorted) {
            var duplicate = false
            for (k in kept) {
                val limit = distanceFactor * min(cell.width, k.width)
                val dx = cell.cx - k.cx
                val dy = cell.cy - k.cy
                if (dx * dx + dy * dy < limit * limit && limit > 0f) {
                    duplicate = true
                    break
                }
            }
            if (!duplicate) kept.add(cell)
        }
        return kept
    }
}
