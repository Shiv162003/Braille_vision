# Page detection with YOLOv8

`best.pt` is a YOLOv8 model trained to find the Braille page in a photo. The notebook crops the detected page, clears the background and resizes it to 750 x 750 for the next step.

## Files

- `Page_Detection_YoloV8.ipynb`: runs the model on `test_img.jpg` and shows the cropped page
- `Pagedetection.ipynb`: earlier contour-based approach (grayscale, blur, edges, perspective warp)
- `mapper.py`: orders the four page corners for the perspective warp
- `best.pt`: trained YOLOv8 weights

## Main function

`process_and_segment_image(image_path, model_path, standard_size=(750, 750))`

- `image_path`: path to the photo
- `model_path`: path to `best.pt`
- `standard_size`: output size for each detected page

## Install

```bash
pip install pillow opencv-python numpy ultralytics ipython
```
