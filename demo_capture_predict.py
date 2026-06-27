import cv2
import numpy as np
import tensorflow as tf
import pyttsx3
from collections import deque

model = tf.keras.models.load_model("asl_model.h5")

classes = [
    "A","B","C","D","E","F","G","H","I","J",
    "K","L","M","N","O","P","Q","R","S","T",
    "U","V","W","X","Y","Z","del","nothing","space"
]

engine = pyttsx3.init()

IMG_SIZE = 64
cap = cv2.VideoCapture(0)

pred_buffer = deque(maxlen=5)
last_spoken = ""
final_label = ""   # 🔥 FIX — yahi missing tha

while True:

    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    size = 300

    x1 = w//2 - size//2
    y1 = h//2 - size//2
    x2 = w//2 + size//2
    y2 = h//2 + size//2

    roi = frame[y1:y2, x1:x2]

    img = cv2.resize(roi, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img, verbose=0)[0]

    confidence = np.max(prediction)
    label = classes[np.argmax(prediction)]

    if confidence > 0.8:
        pred_buffer.append(label)

        if len(pred_buffer) == 5:
            final_label = max(set(pred_buffer), key=pred_buffer.count)

            if final_label != last_spoken:
                engine.stop()
                engine.say(final_label)
                engine.runAndWait()
                last_spoken = final_label

    # UI
    cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)

    cv2.putText(frame, f"Sign: {final_label}",
                (30,50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (0,255,0), 2)

    cv2.putText(frame, f"Conf: {confidence:.2f}",
                (30,90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8, (255,255,0), 2)

    cv2.imshow("LIVE DETECTION", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()