# Sign Language Recognition

A real-time American Sign Language (ASL) Recognition system built using MediaPipe, TensorFlow, and PyQt6. The application detects hand and body landmarks from a webcam feed and translates supported ASL gestures into live subtitles.

## Features

- Real-time ASL gesture recognition
- MediaPipe Holistic landmark detection
- Conv1D + BiLSTM + Attention model
- Live subtitle generation
- PyQt6 desktop application
- TensorFlow/Keras deep learning model

## Tech Stack

- Python
- TensorFlow
- MediaPipe
- OpenCV
- PyQt6
- NumPy

## Installation

pip install -r requirements.txt


## Run

python main_GUI.py


## Train the Model

python model_training.py


## Project Structure

ASL.py
main_GUI.py
model_training.py
model2.keras
holistic_landmarker.task
requirements.txt


# Future Improvements

- Support more ASL gestures
- Improve prediction accuracy
- Export subtitles to text
- Deploy as a web application

# License

This project is intended for educational and research purposes.
