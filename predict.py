#!/usr/bin/env python3
"""Inference demo: predict an NSL alphabet letter from hand landmarks.

Usage:
  python predict.py --landmarks landmarks.csv   # 63 values x0,y0,z0,...,x20,y20,z20
  python predict.py --image hand.jpg            # needs optional mediapipe + opencv
"""
import argparse
from pathlib import Path
import numpy as np
import joblib
from src.features import featurise

ROOT = Path(__file__).parent

def from_image(path):
    try:
        import cv2, mediapipe as mp
    except ImportError as e:
        raise SystemExit("Image mode needs: pip install mediapipe opencv-python") from e
    img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    res = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1).process(img)
    if not res.multi_hand_landmarks:
        raise SystemExit("No hand detected in image.")
    return np.array([[p.x, p.y, p.z] for p in res.multi_hand_landmarks[0].landmark]).ravel()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--landmarks"); ap.add_argument("--image")
    args = ap.parse_args()
    if args.image:
        lm = from_image(args.image)
    elif args.landmarks:
        lm = np.loadtxt(args.landmarks, delimiter=",")
    else:
        ap.error("give --landmarks or --image")
    bundle = joblib.load(ROOT / "results" / "best_model.joblib")
    model = bundle["model"]
    X = featurise(lm.reshape(1, -1))
    pred = model.predict(X)[0]
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
        top = np.argsort(proba)[::-1][:3]
        print("Top predictions:", [(str(model.classes_[i]), round(float(proba[i]), 3)) for i in top])
    print(f"Predicted NSL letter: {pred}")

if __name__ == "__main__":
    main()
