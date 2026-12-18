# Sound Sentinel

Edge-AI acoustic anomaly detection using MFCC features and a Random Forest classifier.
Built for the Tata Technologies InnoVent-27 hackathon ("AI at the Edge" theme).

## What it does
Listens to a machine sound clip (.wav) and classifies it as **normal** or **abnormal (machine fault)**.
On an abnormal sound it prints a warning and plays a beep alert.

## How it works
1. Loads .wav files from the `normal` and `abnormal` folders.
2. Extracts MFCC features (13 coefficients, 3-second clips, 22,050 Hz) using librosa.
3. Trains a Random Forest classifier (100 trees, 80/20 train-test split).
4. Prints the test accuracy.
5. Classifies `test_sound.wav` and raises an alert if an anomaly is detected.

## Tech stack
Python, librosa, NumPy, scikit-learn

## Folder structure
```
Dataset/
  normal/      # normal machine sounds (.wav)
  abnormal/    # faulty machine sounds (.wav)
main.py
test_sound.wav
requirements.txt
```
The full dataset is not included in this repository.

## How to run
```
pip install -r requirements.txt
python main.py
```
Note: the beep alert uses `winsound`, so it runs on Windows.

## Team
Team project, 5 members.
