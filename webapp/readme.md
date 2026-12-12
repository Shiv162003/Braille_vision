# Braille Vision web app

Streamlit app with two modes:

- **Learn Braille**: connect a camera, capture the sheet, then put a finger on a cell to hear the letter.
- **Line Practice**: move along a line of cells and hear each letter.

## Run it

From the repo root:

```bash
pip install -r requirements.txt
cp "5 braille to english/braille_model.h5" webapp/
cd webapp
streamlit run main.py
```

Enter your camera URL when asked, for example a phone IP webcam at `http://<phone-ip>:8080/video`.

## Demo

https://github.com/Shiv162003/Braille_vision/assets/120489897/059dc63b-038b-469a-8f67-b5967bdd858c
