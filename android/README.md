# Braille Vision for Android (proof of concept)

An Android app that reads embossed Braille through the phone camera, fully on the phone.
Hold the phone about 20 cm above a Braille page. The app maps every cell on the page, then
says the letter under your fingertip, or reads the whole page aloud.

Everything here uses permissive licences only (Apache-2.0, MIT, BSD). There is no Ultralytics
or YOLO code and no AGPL or paid component. See [`../THIRD_PARTY_LICENSES.md`](../THIRD_PARTY_LICENSES.md).

**Status:** the app builds and its tests pass in GitHub Actions. It has not been run on a real
phone yet. The dot model reads real Braille book photos reasonably well but not yet the A to Z
sticker learning sheet; see [`../ml/RESULTS.md`](../ml/RESULTS.md).

## How it works

```mermaid
flowchart LR
    A[Camera frame<br/>CameraX] --> B[Dot model<br/>TFLite, tiled]
    A --> C[Fingertip<br/>MediaPipe hands]
    B --> D[Page map<br/>cells + lines]
    C --> E{Cell under<br/>the finger}
    D --> E
    E --> F[Letter<br/>UEB Grade 1]
    F --> G[Speech + vibration<br/>TextToSpeech, Vibrator]
```

1. While the page is clear, the dot model finds every Braille cell and its 6 dots.
2. Cells are grouped into lines and kept on a page map, which follows small camera movements.
3. When a finger covers part of the page, the app looks the fingertip up on the saved map, so
   the cell under the finger is still known even though the camera can't see its dots.
4. The cell's dots become a letter (Unified English Braille, Grade 1), which is spoken, with a
   short vibration when the finger moves to a new cell or line.

## Project layout

```
android/
  core/   plain Kotlin library, no Android. All the logic, with unit tests.
  app/    the Android app: camera, models, speech, screen.
  ARCHITECTURE.md   the full contract every class was built against
ml/       Python code that makes the dot model (synthetic data, training, export, evaluation)
```

`core` is a separate Gradle build included into the app build, so its tests run on any computer
with a JDK, without the Android SDK.

## The classes

### core (pure Kotlin, unit tested)

| Package | Class | What it does |
|---|---|---|
| model | `DotPattern`, `Point`, `Box`, `DetectedCell` | Shared types. A pattern's bit k-1 is dot k, the same as Unicode Braille. |
| language | `BrailleTable`, `EnglishGrade1Table`, `BrailleTables` | Turns a line of cells into text: letters, capitals, numbers, punctuation (UEB Grade 1, no contractions yet). |
| language | `DotSpeech` | Says a cell as dots, for example "dots 1 2 5". |
| vision | `GrayFrame`, `FramePreprocessor` | Camera image to a scaled grayscale frame for the model. |
| vision | `ModelSpec`, `Tile`, `TilePlanner` | The model's input and output sizes, and how a big frame is cut into overlapping 320 px tiles. |
| vision | `ModelOutputDecoder` | Turns the model's 80 x 80 x 9 output into cells with dots and a confidence. Checked against the Python decoder on the same output (`GoldenDecoderTest`). |
| vision | `CellMerger` | Removes the duplicates where tiles overlap. |
| vision | `ScaleController` | Picks how much to zoom so cells are the size the model was trained on. |
| layout | `LineAssembler`, `BrailleLine`, `LineToken` | Groups cells into lines and finds the spaces between words, including on a tilted page. |
| reading | `PageMap` | Keeps the page's cells between frames, follows camera drift, and ignores what the hand covers. |
| reading | `GuidanceAdvisor` | Spoken hints when no Braille is found: too dark, move closer, hold still. |
| reading | `ReadingSession` | Puts it together: per frame, it updates the map, finds the cell under the finger, and emits what to say and which vibration to play. |

### app (Android)

| Package | Class | What it does |
|---|---|---|
| camera | `CameraFrameSource`, `AnalyzedFrame` | CameraX preview and frame analysis, torch on and off. |
| ml | `DotDetector` | Runs `braille_dots.tflite` on the tiles (TensorFlow Lite, CPU). |
| ml | `FingerTracker` | MediaPipe Hand Landmarker; uses the index fingertip. |
| ml | `FrameProcessor` | Runs the finger every frame and the dot model when it is needed, off the main thread. |
| output | `SpeechOutput`, `HapticOutput` | Android TextToSpeech and vibration. |
| ui | `ReaderViewModel`, `ReaderScreen`, `OverlayCanvas` | The screen: camera preview with cells drawn on top, the last cell in large text, and buttons. Works with TalkBack. |
| (root) | `MainActivity` | Asks for the camera permission and shows the reader. |

## Using the app

- **Explore** (default): put your finger on a cell and hear it, for example "Line 2, cell 4: b".
- **Read page**: reads the whole page aloud, line by line.
- **Repeat**: says the last cell again, with its dots.
- **Rescan**: forgets the page and maps it again.
- **Mode**: switches between Explore and Read.
- **Light**: turns the phone light on or off.

The app needs only the camera permission. Nothing leaves the phone.

## Build and install

### Easiest: download the APK that GitHub built

1. Open the repo's **Actions** tab, then the newest green **Android POC** run.
2. Under **Artifacts**, download `braille-vision-debug-apk` and unzip it.
3. Copy `app-debug.apk` to an Android 8.0 (API 26) or newer phone and open it. The phone will
   ask you to allow installing apps from that source.

### Build it yourself

You need JDK 17 and the Android SDK (Android Studio installs both).

```bash
cd android
./gradlew :app:assembleDebug          # APK in app/build/outputs/apk/debug/
./gradlew :app:installDebug           # installs on a connected phone with USB debugging on
```

Or open the `android` folder in Android Studio and press Run.

The build downloads MediaPipe's hand model (`hand_landmarker.task`, Apache-2.0) from Google
into `app/src/main/assets/` the first time. The dot model `braille_dots.tflite` is already in
the repo.

### Tests

```bash
cd android
./gradlew -p core test                 # core library, no Android SDK needed
./gradlew :app:testDebugUnitTest       # app unit tests
cd ../ml && python -m pytest tests -q   # training code
```

Current results: 123 core tests, 3 app tests and 50 ML tests, all passing.

## Changing the dot model

The model is made in `ml/` from synthetic Braille pages drawn in code, so no outside images are
needed and there is no dataset licence to worry about. `ml/RESULTS.md` has the commands. After
training, export to `android/app/src/main/assets/braille_dots.tflite`, regenerate the golden
test files with `ml/scripts/make_kotlin_golden.py`, and run the core tests.

To check the model on your own photo before building the app:

```bash
cd ml
python scripts/read_photo.py --model ../android/app/src/main/assets/braille_dots.tflite \
    --image my_photo.jpg --out read.png
```

## What's next

1. Try it on a real phone: speed, how well the fingertip lines up with the cell, and how it
   sounds with TalkBack.
2. Get the A to Z learning sheet working: take 30 to 50 photos of it (and similar sheets) and
   fine-tune, or add printed letters and sticker-style dots to the synthetic pages.
3. Reduce false cells from back-side dimples on two-sided book pages.
4. Add Grade 2 contractions and Bharati Braille tables.
