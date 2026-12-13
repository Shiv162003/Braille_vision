# Braille Vision for Android: architecture and class contracts

This file is the contract every part of the proof of concept is built against.
Each class below has one owner, a clear job, and a fixed public API. If you need
to change an API, change it here first.

## The idea in one paragraph

The phone camera looks at a Braille page. A small on-device neural network finds
every Braille cell in the picture and says which of its 6 dots are raised. While
the page is clear, the app builds a **page map**: every cell, where it is and what
it says. When a finger comes onto the page, MediaPipe finds the fingertip and the
app looks up the cell under it **on the saved map** (the finger hides the dots, so
we never try to read them through the finger). The cell's meaning is spoken
aloud, with a short vibration each time the finger moves to a new cell. A "Read
page" button reads the whole map line by line.

```
CameraX frame (Y plane + RGB)
   ├── FingerTracker (MediaPipe Hand Landmarker) ──► fingertip point
   └── DotDetector (TFLite)
         TilePlanner ► FramePreprocessor ► model ► ModelOutputDecoder ► CellMerger
                                                                       │ cells
ReadingSession  ◄────────────── FrameObservation(cells, fingertip, luma)
   ├── PageMap (cells kept across frames, voting, drift correction)
   ├── LineAssembler (cells ► lines and word gaps)
   ├── BrailleTable (patterns ► text and spoken meaning)
   └── GuidanceAdvisor (spoken hints: closer, farther, too dark, cut off)
   ──► ReaderEvent list: Speak, Haptic, Hint, PageReady
ReaderViewModel ► SpeechOutput (TextToSpeech), HapticOutput (Vibrator), Compose UI + TalkBack
```

## Repository layout

```
android/
  core/            pure Kotlin (JVM) library: all logic, no Android imports, unit tested
  app/             Android app: camera, models, speech, vibration, Compose UI
  gradlew          Gradle wrapper (8.11.1)
ml/                Python: synthetic data, model training, evaluation, TFLite export
```

`android/core` is its own Gradle build (`./gradlew -p core test` from `android/`)
so it compiles and tests anywhere with JDK 17+. `android/settings.gradle.kts`
includes it with `includeBuild("core")`, and the app depends on
`com.braillevision:core`.

## Coordinates and conventions

- **Upright frame**: the camera image after rotating by the camera's
  `rotationDegrees`, so "up" in the frame is "up" on the phone held in portrait.
  Every point and box in `core` is in pixels of the upright frame.
- **Dots**: numbered 1, 2, 3 down the left column and 4, 5, 6 down the right.
  `DotPattern.bits` bit (k-1) is dot k (same as Unicode Braille and AngelinaDataset).
- **Cell box**: the box around the cell's full 2 x 3 dot grid, whether or not
  each dot is raised, plus a margin of about 0.45 dot spacings on each side
  (width ≈ 1.9 d, height ≈ 2.9 d, measured to match the AngelinaDataset boxes).
  Centre = centre of the dot grid.
- Times are milliseconds (`Long`), from the frame timestamp.

## The ML model contract (`ml/` produces it, `app/` and `core/` consume it)

File: `android/app/src/main/assets/braille_dots.tflite` (float32 weights or float16, no quantised I/O).

| | Shape | Meaning |
|---|---|---|
| Input `0` | `[1, 320, 320, 1]` float32 | grayscale pixels / 255, so 0..1. Row-major (y, x). |
| Output `0` | `[1, 80, 80, 9]` float32 | output stride 4: output cell (i, j) covers input pixels y in [4i, 4i+4), x in [4j, 4j+4) |

Output channels (sigmoid / scaling already applied inside the model):

| Channel | Meaning | Range |
|---|---|---|
| 0 | cell-centre heatmap: peak ≈ 1 at the output pixel holding a cell centre, Gaussian fall-off | 0..1 |
| 1..6 | probability that dot 1..6 of the cell centred here is raised (meaningful at cell centres) | 0..1 |
| 7 | cell box width in input pixels / 64 (2 x sigmoid in the model) | 0..2 |
| 8 | cell box height in input pixels / 64 (2 x sigmoid in the model) | 0..2 |

Decoding (implemented identically in `ml/braille_dots/decode.py` and `core` `ModelOutputDecoder`):

1. A peak is an output pixel whose channel-0 value is ≥ `centerThreshold` (default 0.35)
   and is the maximum of its 3 x 3 neighbourhood (ties: keep the first in row-major order).
2. Sub-pixel refinement: offset = weighted mean of the 3 x 3 channel-0 values around the
   peak (clamped at borders), in output pixels.
3. Centre in input pixels: `x = (j + 0.5 + dx) * 4`, `y = (i + 0.5 + dy) * 4`.
4. Dot k raised when channel k at the peak pixel ≥ `dotThreshold` (default 0.5).
5. Width = ch7 × 64, height = ch8 × 64 (input pixels) at the peak pixel.
6. Map back to the frame through the tile (see `Tile`).

Scale: the model is trained on cells whose box height is 20..64 input pixels
(median around 34). The app picks a tile scale so cells land in that range
(`ScaleController`).

## Classes

Package root `com.braillevision.core`. All public classes need KDoc and unit tests.

### `model` (done, shared): `DotPattern`, `Point`, `Box`, `DetectedCell`
See `core/src/main/kotlin/com/braillevision/core/model/Model.kt`. Do not change.

### `vision` package (owner: vision agent)

```kotlin
/** 8-bit luminance image, e.g. the Y plane of a CameraX YUV_420_888 frame. */
class GrayFrame(val width: Int, val height: Int, val data: ByteArray, val rowStride: Int = width) {
    operator fun get(x: Int, y: Int): Int        // 0..255, unsigned
    fun rotated(degrees: Int): GrayFrame         // 0, 90, 180, 270 clockwise; returns a packed copy (rowStride == width)
    fun meanLuma(step: Int = 8): Float           // average brightness 0..255, sampling every `step` pixels
}

/** One square region of the frame fed to the model. */
data class Tile(val x: Float, val y: Float, val sourceSize: Float, val inputSize: Int = ModelSpec.INPUT_SIZE) {
    val scale: Float get() = inputSize / sourceSize   // model pixels per frame pixel
    fun toFrame(inputX: Float, inputY: Float): Point  // model input pixels -> frame pixels
}

object ModelSpec {
    const val INPUT_SIZE = 320; const val OUTPUT_STRIDE = 4; const val OUTPUT_SIZE = 80
    const val CHANNELS = 9; const val SIZE_SCALE = 64f
    const val CENTER_THRESHOLD = 0.35f; const val DOT_THRESHOLD = 0.5f
}

class TilePlanner(val inputSize: Int = ModelSpec.INPUT_SIZE, val overlapFraction: Float = 0.15f) {
    /** Tiles covering `roi` (default whole frame) at `scale` model pixels per frame pixel.
     *  sourceSize = inputSize / scale. Tiles overlap by overlapFraction of sourceSize, the last tile in
     *  each row/column is shifted back to end exactly at the frame edge (no tile hangs past the frame
     *  unless the frame is smaller than one tile, in which case one tile at (0,0) is used). */
    fun plan(frameWidth: Int, frameHeight: Int, scale: Float, roi: Box? = null): List<Tile>
}

class FramePreprocessor {
    /** Fills `out` (inputSize*inputSize floats, row-major) with the tile's pixels / 255 using bilinear
     *  sampling. Samples outside the frame clamp to the nearest edge pixel. */
    fun fill(frame: GrayFrame, tile: Tile, out: FloatArray)
}

class ModelOutputDecoder(val centerThreshold: Float = ModelSpec.CENTER_THRESHOLD,
                         val dotThreshold: Float = ModelSpec.DOT_THRESHOLD) {
    /** `output` is the model's [80*80*9] output, HWC row-major. Returns cells in frame pixels via `tile`.
     *  Follows the decoding steps in "The ML model contract" exactly. */
    fun decode(output: FloatArray, tile: Tile): List<DetectedCell>
}

class CellMerger(val distanceFactor: Float = 0.5f) {
    /** Non-maximum suppression across overlapping tiles: two cells are duplicates when their centres are
     *  closer than distanceFactor * min(widths). Keeps the higher-confidence one. Output sorted by confidence desc. */
    fun merge(cells: List<DetectedCell>): List<DetectedCell>
}

/** Picks the tile scale so cells land at the model's preferred size. */
class ScaleController(val targetCellHeight: Float = 34f, val minScale: Float = 0.3f,
                      val maxScale: Float = 2.0f, initialScale: Float = 1.0f) {
    val scale: Float
    /** Given cells detected at the current scale (frame pixels), move the scale toward
     *  targetCellHeight / median(cell height in frame pixels), damped (at most x1.5 or /1.5 per call),
     *  clamped to [minScale, maxScale]. Needs >= 5 cells to change anything. Returns the new scale. */
    fun update(cells: List<DetectedCell>): Float
    fun reset()
}
```

### `layout` package (owner: vision agent)

```kotlin
sealed interface LineToken {
    data class Cell(val cell: DetectedCell) : LineToken    // or MappedCell's DetectedCell view, see PageMap
    data object Space : LineToken
}
data class BrailleLine(val tokens: List<LineToken>) {
    val cells: List<DetectedCell>                         // tokens that are cells, in order
    val patterns: List<DotPattern?>                       // null for Space, in order
}

class LineAssembler(val lineGapFactor: Float = 0.6f, val wordGapFactor: Float = 1.6f) {
    /** Groups cells into lines (top to bottom) and orders each line left to right.
     *  Two cells are on the same line when their centre y differs by < lineGapFactor * median cell height.
     *  Handles a slightly tilted page (fit lines by clustering on y after removing the median slope of
     *  neighbouring cells). Inserts one Space where the horizontal gap between consecutive cell centres is
     *  > wordGapFactor * the line's typical cell pitch (median neighbour distance, or 1.4 * median width
     *  when the line has < 3 cells). */
    fun assemble(cells: List<DetectedCell>): List<BrailleLine>
}
```

### `language` package (owner: language agent)

```kotlin
interface BrailleTable {
    val id: String                 // "en-grade1"
    val displayName: String        // "English, uncontracted (Grade 1)"
    val localeTag: String          // "en-US", for TextToSpeech
    /** Translates a line of cells (null = space) into text, applying indicators (capital, number). */
    fun translate(cells: List<DotPattern?>): String
    /** What one cell means at `index`, in context, as words to speak, e.g. "a", "capital B", "1",
     *  "number sign", "comma", "space". Unknown patterns: "dots 1 2 5". */
    fun meaningAt(cells: List<DotPattern?>, index: Int): String
}

class EnglishGrade1Table : BrailleTable    // UEB uncontracted: a-z, capital indicator (dot 6) and capital-word
                                           // indicator (6,6), numeric indicator (3456) with a-j = 1-0 until a space
                                           // or a non a-j letter, common punctuation: , ; : . ! ? ' - ( ) "
object DotSpeech { fun describe(p: DotPattern): String }   // "dots 1, 2 and 5", "no dots", "dot 1"
object BrailleTables { val all: List<BrailleTable>; fun byId(id: String): BrailleTable; val default: BrailleTable }
```
Only include mappings you are sure of from the UEB standard. Mark nothing as supported that is not.

### `reading` package (owner: reading agent)

```kotlin
data class MappedCell(val id: Int, val cell: DetectedCell, val observations: Int, val lastSeenMs: Long)

class PageMap(val matchFactor: Float = 0.5f, val minObservations: Int = 2, val driftCorrection: Boolean = true) {
    val size: Int
    /** Merges one frame of detections into the map.
     *  - A detection matches a mapped cell when the centres are closer than matchFactor * mapped width.
     *  - Matched: running average of position/size, dot probabilities averaged (vote) and the pattern
     *    re-thresholded at 0.5, observations++.
     *  - Unmatched: added as a new cell with observations = 1.
     *  - Detections within `occluderRadius` of `occluder` (the fingertip) are ignored, and mapped cells
     *    there are never removed: the finger hides them, it doesn't delete them.
     *  - Drift: if >= 5 detections match and their median offset from the mapped cells is larger than
     *    0.25 * median cell width, shift the whole map by that offset first (phone moved a little).
     *  Returns what happened. */
    fun update(cells: List<DetectedCell>, timestampMs: Long, occluder: Point? = null, occluderRadius: Float = 0f): MapUpdate
    fun stableCells(): List<MappedCell>        // observations >= minObservations
    /** The stable cell at `point`: the one whose box expanded by `slackFactor` * its size contains the point,
     *  nearest centre wins; null if none. */
    fun cellAt(point: Point, slackFactor: Float = 0.35f): MappedCell?
    fun lines(assembler: LineAssembler = LineAssembler()): List<BrailleLine>   // from stable cells
    fun clear()
}
data class MapUpdate(val matched: Int, val added: Int, val shift: Point?)

data class FrameObservation(
    val timestampMs: Long, val frameWidth: Int, val frameHeight: Int,
    val meanLuma: Float,
    val cells: List<DetectedCell>?,    // null when the detector did not run on this frame
    val fingertip: Point?,             // index fingertip, null when no hand
)

enum class ReadingMode { EXPLORE, READ_PAGE }
enum class HapticKind { NEW_CELL, NEW_LINE, NO_CELL, PAGE_READY }

sealed interface ReaderEvent {
    data class Speak(val text: String, val interrupt: Boolean) : ReaderEvent
    data class Haptic(val kind: HapticKind) : ReaderEvent
    data class Hint(val text: String) : ReaderEvent        // also spoken by the app
    data class PageReady(val cells: Int, val lines: Int) : ReaderEvent
    data class FingerOnCell(val cell: MappedCell?, val lineIndex: Int, val indexInLine: Int, val meaning: String?) : ReaderEvent
}

class GuidanceAdvisor(val minCellHeight: Float = 14f, val maxCellHeight: Float = 90f,
                      val darkLuma: Float = 45f, val noCellsAfterMs: Long = 2500, val repeatAfterMs: Long = 5000) {
    /** At most one hint per call, and the same hint at most once per repeatAfterMs. Order of priority:
     *  too dark > no Braille seen for noCellsAfterMs > cells cut off at an edge (a cell box within 2% of the
     *  frame edge on one side only: "Braille is cut off on the left. Move the phone left.")
     *  > too small ("Move the phone closer.") > too big ("Move the phone farther away."). */
    fun advise(obs: FrameObservation): String?
}

class ReadingSession(
    var table: BrailleTable,
    val pageMap: PageMap = PageMap(),
    val advisor: GuidanceAdvisor = GuidanceAdvisor(),
    val dwellMs: Long = 250,
    val pageReadyCells: Int = 6,
) {
    var mode: ReadingMode
    /** Feed every frame. EXPLORE: fingertip dwelling >= dwellMs on a stable cell different from the last
     *  announced one emits FingerOnCell, Speak(meaning, interrupt = true) and Haptic(NEW_CELL, or NEW_LINE if
     *  the line changed). Finger on the page but on no cell for >= dwellMs: Haptic(NO_CELL) once.
     *  Detections update the page map with the fingertip as occluder (radius 1.5 * median cell height).
     *  First time the map has >= pageReadyCells stable cells: PageReady + Speak("Page ready. N lines found.
     *  Put your finger on the Braille.") + Haptic(PAGE_READY). Hints from the advisor become Hint events
     *  (not while a finger is on a cell). */
    fun onFrame(obs: FrameObservation): List<ReaderEvent>
    /** All stable lines translated, joined with ". " pauses; "I can't see any Braille yet." when empty. */
    fun readPage(): ReaderEvent.Speak
    /** Repeats the last announced cell's meaning, adding its dots: "b, dots 1 and 2". */
    fun repeatLast(): ReaderEvent.Speak?
    fun reset()                             // clears the map and state
}
```

### `app` module (owners: Android platform agent and Android UI agent)

Package `com.braillevision.app`.

| Class | Owner | Job |
|---|---|---|
| `camera/CameraFrameSource` | platform | CameraX Preview + ImageAnalysis (YUV_420_888, 1280x960 target, KEEP_ONLY_LATEST, back camera). Calls `onFrame(AnalyzedFrame)` on a background executor and closes the ImageProxy. Torch on/off. |
| `camera/AnalyzedFrame` | platform | `gray: GrayFrame` (upright, Y plane rotated), `rgb: Bitmap` (upright, for MediaPipe; built lazily), `timestampMs`. |
| `ml/DotDetector` | platform | Loads `braille_dots.tflite` from assets with `org.tensorflow.lite.Interpreter` (4 threads, XNNPACK). `detect(frame: GrayFrame, scale: Float, roi: Box? = null): List<DetectedCell>` = TilePlanner, FramePreprocessor, run, ModelOutputDecoder, CellMerger. Reuses buffers. `close()`. Reports last inference time. |
| `ml/FingerTracker` | platform | MediaPipe Tasks `HandLandmarker` (asset `hand_landmarker.task`, RunningMode.VIDEO, 1 hand). `track(bitmap, timestampMs): Point?` = index fingertip (landmark 8) in upright frame pixels. `close()`. |
| `ml/FrameProcessor` | platform | Per frame: fingertip every frame; dots every frame until the map is ready, then every 6th frame or when no finger is present; keeps a `ScaleController`; builds `FrameObservation`; hands it to a callback. Never blocks the UI thread. |
| `output/SpeechOutput` | platform | Android `TextToSpeech`, language from `BrailleTable.localeTag`, `speak(text, interrupt)`, slight rate boost, shutdown. |
| `output/HapticOutput` | platform | `Vibrator`/`VibratorManager`: distinct short patterns per `HapticKind`, no-op if no vibrator. |
| `ui/ReaderViewModel` | UI | Owns `ReadingSession`; receives observations; turns `ReaderEvent`s into speech, haptics and `ReaderUiState` (StateFlow): cells to draw, fingertip, last meaning, status text, mode, fps. Buttons: read page, repeat, rescan (reset), torch, mode. |
| `ui/ReaderScreen` + `ui/OverlayCanvas` | UI | Compose: camera preview (PreviewView in AndroidView, FIT_CENTER), overlay drawn in the same FIT_CENTER mapping (cell boxes, dots, fingertip), large high-contrast buttons, live-region status text for TalkBack, all controls with content descriptions. Works fully with TalkBack and without looking. |
| `MainActivity` | UI | Edge-to-edge Compose host, camera permission (spoken explanation when denied), keeps screen on, portrait. |
| build files, manifest, CI | UI | `android/settings.gradle.kts`, `android/build.gradle.kts`, `android/gradle/libs.versions.toml`, `app/build.gradle.kts` (downloads `hand_landmarker.task` into assets at build time if missing), `AndroidManifest.xml`, `.github/workflows/android.yml` (builds core tests + debug APK, uploads the APK). |

## Licences

Only permissive licences in what ships: Apache-2.0, MIT, BSD. See `THIRD_PARTY_LICENSES.md`.
No Ultralytics (AGPL), no GPL/LGPL code in the app. The shipped dot model is trained only on synthetic
pages generated by `ml/`; the AngelinaDataset (no licence published) is used only to measure accuracy
on real photos and is never redistributed.

### Exact app-module signatures (platform agent writes them, UI agent calls them)

```kotlin
package com.braillevision.app.camera
/** One analysed camera frame. `gray` is the upright Y plane. `rgb` is built on first access and is only
 *  valid inside the onFrame callback (the ImageProxy is closed when the callback returns). */
class AnalyzedFrame(val gray: GrayFrame, val timestampMs: Long, rgbProvider: () -> Bitmap) { val rgb: Bitmap }
class CameraFrameSource(context: Context, lifecycleOwner: LifecycleOwner,
                        analysisExecutor: java.util.concurrent.Executor, onFrame: (AnalyzedFrame) -> Unit) {
    fun bind(previewView: androidx.camera.view.PreviewView)   // main thread; uses ProcessCameraProvider
    fun setTorch(on: Boolean)
    val hasTorch: Boolean
    fun unbind()
}

package com.braillevision.app.ml
class DotDetector(context: Context, modelAsset: String = "braille_dots.tflite", numThreads: Int = 4) : java.io.Closeable {
    fun detect(frame: GrayFrame, scale: Float, roi: Box? = null): List<DetectedCell>
    val lastInferenceMs: Long
}
class FingerTracker private constructor(...) : java.io.Closeable {
    fun track(bitmap: Bitmap, timestampMs: Long): Point?        // index fingertip, upright frame pixels
    companion object { fun createOrNull(context: Context, modelAsset: String = "hand_landmarker.task"): FingerTracker? }
}
data class FrameDebug(val detectMs: Long, val fingerMs: Long, val scale: Float, val detectorRan: Boolean)
class FrameProcessor(private val detector: DotDetector, private val fingerTracker: FingerTracker?,
                     private val onObservation: (FrameObservation, FrameDebug) -> Unit) {
    @Volatile var mapReady: Boolean       // the view model sets it after PageReady; detection then slows down
    fun process(frame: AnalyzedFrame)     // called on the analysis thread
    fun reset()                           // scale back to 1.0, mapReady = false
}

package com.braillevision.app.output
class SpeechOutput(context: Context, onReady: () -> Unit = {}) {
    fun setLocale(tag: String); fun speak(text: String, interrupt: Boolean); fun stop(); fun shutdown()
}
class HapticOutput(context: Context) { fun play(kind: HapticKind) }
```

Threading: `CameraFrameSource` delivers frames on one single-thread analysis executor owned by the view model.
`FrameProcessor.process` and `ReadingSession.onFrame` run there. Button actions on the main thread call the
session under the same lock (`synchronized(sessionLock)`). UI state is a `StateFlow<ReaderUiState>`.
