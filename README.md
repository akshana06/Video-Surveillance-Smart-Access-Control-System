# Video Surveillance Smart Access Control System

A college project that explores face detection and recognition on a selected video, separates known and unknown detections, and generates an HTML summary report.

## Features in the supplied source code
- Select a video file for processing
- Detect faces using OpenCV Haar cascades
- Predict a face label using the LBPH face recognizer
- Save detected frames into `known/` or `unknown/` folders
- Generate an HTML summary report
- Display a known-person access page and an unknown-person alert page

## Technologies
Python, OpenCV (opencv-contrib-python), NumPy, HTML, CSS, JavaScript

## Privacy note
This public repository intentionally does not include face photographs, CCTV/video files, captured detections, personal datasets, or trained biometric model files. Use only images and videos that you own or have explicit permission to process. Do not commit personal or identifiable face data.

## Project files
- `create_dataset.py` – extracts face samples from `videos/known_face_video.mp4`
- `train_model.py` – trains an LBPH model from the local `dataset/` folder
- `recognize_face.py` – processes a selected video and generates a report
- `known.html`, `unknown.html`, `style.css` – result pages and styling

## Local setup (Windows)
1. Install Python.
2. Open a terminal in this project folder.
3. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```
4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
5. Add your own permitted face samples under `dataset/1/` and your own test video under `videos/known_face_video.mp4`. The supplied scripts expect this folder structure.
6. Create a local dataset and train the model:
   ```bash
   python create_dataset.py
   python train_model.py
   ```
7. Run video recognition:
   ```bash
   python recognize_face.py
   ```

The scripts and folder paths are preserved from the college project. Local dataset, video, and trained model files are not included, so the project requires your own permitted test data and a locally generated `trainer.yml` before recognition can run.

## Important limitations
This is an educational prototype, not a production security or access-control system. Face recognition can make mistakes and must not be used as the sole basis for real-world access decisions. Review and test the code with consented sample data before use.
