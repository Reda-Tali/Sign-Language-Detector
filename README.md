# Sign Language Detection Project

This is a simple student project.
It can detect hand signs with camera.
It can also help you write text from signs.

## What this project does

- Collect sign images from webcam
- Train a small AI model
- Detect signs in real time
- Build text with keyboard keys

## Project folders

- `sign_language_detector/src/collect_data.py` : collect images
- `sign_language_detector/src/train_model.py` : train model
- `sign_language_detector/src/realtime_detection.py` : test camera detection
- `sign_language_detector/src/data` : image dataset folders
- `sign_language_detector/src/sign_language_model.h5` : saved model file

## Requirements

- Windows + webcam
- Python installed
- Internet for first package install

## Setup

1. Open terminal in project root.

2. Activate virtual environment:
   ```
   .\.venv\Scripts\Activate.ps1
   ```

3. Install dependencies:
   ```
   pip install -r requirements.txt
   ```

## Usage

1. Collect images:
   ```
   cd sign_language_detector/src
   python collect_data.py
   ```

2. Train the model:
   ```
   python train_model.py
   ```

3. Run real-time detection and write text:
   ```
   python realtime_detection.py
   ```

## Controls in real-time window

- `A` add current sign to text
- `S` add space
- `B` remove last character
- `C` clear all text
- `ESC` stop program

## Tips for better result

- Use good light on your hand
- Keep hand near center of camera
- Keep background simple
- Collect same number of images for each class

## If you have problem

- If camera does not open: close other apps that use camera
- If model file is missing: run training again
- If detection is weak: collect more images and retrain

## Future improvement

- Add more letters and words
- Use hand landmark model for better accuracy
- Add auto typing without key press
