import cv2
import numpy as np
import tensorflow as tf
import pyttsx3

# Load trained model
model = tf.keras.models.load_model("asl_model.h5")

# Class labels (ASL dataset order)
classes = [
    'A','B','C','D','E','F','G','H','I','J',
    'K','L','M','N','O','P','Q','R','S','T',
    'U','V','W','X','Y','Z','del','nothing','space'
]

# Text to speech engine
engine = pyttsx3.init()

IMG_SIZE = 64

cap = cv2.VideoCapture(0)

print("Press SPACE to detect sign")
print("Press ESC to exit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # ROI box (center square)
    h, w, _ = frame.shape
    size = 300
    x1 = w//2 - size//2
    y1 = h//2 - size//2
    x2 = w//2 + size//2
    y2 = h//2 + size//2
