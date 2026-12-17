import numpy as np
import librosa
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import winsound
import time

def extract_features(file_path):
    y, sr = librosa.load(file_path, sr=22050, duration=3)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    return np.mean(mfcc.T, axis=0)

def load_dataset(normal_folder, abnormal_folder):
    X, y = [], []
    for file in os.listdir(normal_folder):
        if file.endswith(".wav"):
            path = os.path.join(normal_folder, file)
            X.append(extract_features(path))
            y.append(0)
    for file in os.listdir(abnormal_folder):
        if file.endswith(".wav"):
            path = os.path.join(abnormal_folder, file)
            X.append(extract_features(path))
            y.append(1)
    return np.array(X), np.array(y)

def train_model(normal_folder, abnormal_folder):
    print("Loading dataset and extracting features...")
    X, y = load_dataset(normal_folder, abnormal_folder)
    if len(X) < 4:
        print("ERROR: Need at least 2 normal + 2 abnormal wav files.")
        return None
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    accuracy = model.score(X_test, y_test)
    print("Model trained! Test Accuracy: " + str(round(accuracy*100, 2)) + "%")
    return model

def beep_alert():
    for _ in range(3):
        winsound.Beep(1000, 400)
        time.sleep(0.2)

def predict_sound(model, file_path):
    features = extract_features(file_path).reshape(1, -1)
    prediction = model.predict(features)[0]
    if prediction == 1:
        print("ANOMALY DETECTED - Machine fault sound identified!")
        beep_alert()
    else:
        print("Normal sound - machine operating fine.")

if __name__ == "__main__":
    NORMAL_FOLDER = "Dataset/normal"
    ABNORMAL_FOLDER = "Dataset/abnormal"
    TEST_FILE = "test_sound.wav"
    model = train_model(NORMAL_FOLDER, ABNORMAL_FOLDER)
    if model is not None and os.path.exists(TEST_FILE):
        print("Testing on: " + TEST_FILE)
        predict_sound(model, TEST_FILE)
    elif model is not None:
        print("Place a test_sound.wav file in this folder to test detection.")