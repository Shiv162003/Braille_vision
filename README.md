<p align="center">
  <img src="docs/images/logo.jpg" alt="Braille Vision logo" width="160">
</p>

<h1 align="center">Braille Vision</h1>

<p align="center">
  Learn Braille without a teacher. A camera watches your finger on a Braille sheet, works out which letter you are touching, and says it out loud.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/YOLOv8-page%20detection-00FFFF" alt="YOLOv8">
  <img src="https://img.shields.io/badge/MediaPipe-hand%20tracking-0097A7" alt="MediaPipe">
  <img src="https://img.shields.io/badge/TensorFlow-CNN-FF6F00?logo=tensorflow&logoColor=white" alt="TensorFlow">
  <img src="https://img.shields.io/badge/Streamlit-web%20app-FF4B4B?logo=streamlit&logoColor=white" alt="Streamlit">
</p>

<p align="center">
  <b>New:</b> a cleaned-up rebuild with a tested Python package and app lives in
  <a href="https://github.com/Shiv162003/braille-vision-app">braille-vision-app</a>.
</p>

---

## The problem

The first steps of learning Braille usually need a trained teacher and special material. That makes it slow and costly to start, and many learners never get past the basics. Braille Vision lets a learner practise on their own: put a finger on a cell, hear the letter.

## Demo

https://github.com/Shiv162003/Braille_vision/assets/120489897/ee7c64d7-b726-4b2b-8c38-835933b7323c

## How it works

<table>
<tr>
<td width="45%"><img src="docs/images/pipeline.jpg" alt="Braille Vision pipeline"></td>
<td>

1. **Capture** a photo of the Braille sheet from a webcam or a phone camera.
2. **Find the page** with a YOLOv8 model and crop it.
3. **Split the page into cells**, one box per Braille letter.
4. **Take a second photo with the hand** on the sheet and find the index fingertip with MediaPipe.
5. **Match the fingertip to a cell**, then read that cell with a small CNN.
6. **Speak the letter** with gTTS. Voice commands work through speech recognition.

</td>
</tr>
</table>

<table>
<tr>
<td align="center"><img src="docs/images/page_detected.jpg" alt="Detected Braille page" width="260"><br><sub>Page found and cropped</sub></td>
<td align="center"><img src="docs/images/cell_grid.jpg" alt="Sheet split into cells" width="340"><br><sub>Sheet split into letter cells</sub></td>
</tr>
<tr>
<td align="center"><img src="docs/images/hand_landmarks.jpg" alt="Hand landmarks" width="300"><br><sub>Hand landmarks from MediaPipe</sub></td>
<td align="center"><img src="docs/images/fingertip.jpg" alt="Index fingertip located" width="300"><br><sub>Index fingertip located (green dot)</sub></td>
</tr>
</table>

## What's in this repo

Each step has its own folder and notebook, so you can run and study them one at a time.

| Step | Folder | What it does |
|---|---|---|
| 0 | [`0 Preprocessing`](0%20Preprocessing/Image_Preprocessing.ipynb) | Grayscale, blur, median filter and histogram checks on sheet photos |
| 1 | [`1 Image Acquisition`](1%20Image%20Acquisition/imageinput.ipynb) | Grabs a frame from a webcam or phone IP camera |
| 2 | [`2 Page detection`](2%20Page%20detection/Page_Detection_YoloV8.ipynb) | YOLOv8 model (`best.pt`) that finds and crops the Braille page |
| 3 | [`3 Page segmentation`](3%20Page%20segmentation/image_segmentation.ipynb) | Splits the page into a 3 x 10 grid of letter cells |
| 4 | [`4 Hand_nail_detection`](4%20Hand_nail_detection/Hand_nail_detection.ipynb) | MediaPipe hand tracking to find the index fingertip |
| 5 | [`5 braille to english`](5%20braille%20to%20english/Model.ipynb) | CNN that reads a 32 x 32 cell image as one of 26 letters |
| 6 | [`6 text to speech`](6%20text%20to%20speech/text_to_speech.ipynb) | Says the letter out loud with gTTS |
| 7 | [`7 speech to text`](7%20speech%20to%20text/speech%20to%20text.ipynb) | Listens for voice input with SpeechRecognition |
| App | [`webapp`](webapp) | Streamlit app with Learn Braille and Line Practice modes |

The letter CNN in step 5 reached about 84% accuracy on its held-out test split (see the notebook output).

## Run the web app

```bash
git clone https://github.com/Shiv162003/Braille_vision.git
cd Braille_vision
pip install -r requirements.txt
cp "5 braille to english/braille_model.h5" webapp/
cd webapp
streamlit run main.py
```

The app asks for a camera URL. An Android phone running an IP webcam app works well, for example `http://<phone-ip>:8080/video`.

## Android app

The [`android`](android/README.md) folder has a phone app that does the same job fully on the phone. It finds Braille dots with its own small model, trained only on generated Braille pages ([`ml`](ml)), tracks the fingertip with MediaPipe, and speaks the letter under your finger. It uses only permissive licences (Apache, MIT and BSD), so it does not use YOLOv8; see [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md).

GitHub Actions builds an installable debug APK on every change: open the newest **Android POC** run in the Actions tab and download `braille-vision-debug-apk`. Measured accuracy, and what still fails, are in [`ml/RESULTS.md`](ml/RESULTS.md). It is a proof of concept and has not been tested on a phone yet.

## Built with

Python, OpenCV, Ultralytics YOLOv8, MediaPipe, TensorFlow / Keras, gTTS, SpeechRecognition and Streamlit.

## Team

Built by **Shivansh Nautiyal**, **Riya Aggarwal** and **Shantanu Rokde** at Symbiosis Institute of Technology, Pune.

<p align="center">
  <img src="docs/images/braille_alphabet.jpg" alt="Braille alphabet A to Z" width="520">
</p>
