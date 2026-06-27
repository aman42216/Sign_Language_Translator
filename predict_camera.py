import cv2
import numpy as np
import tensorflow as tf

# Load model
model = tf.keras.models.load_model("asl_model.h5")

classes = [
    "A","B","C","D","E","F","G","H","I","J",
    "K","L","M","N","O","P","Q","R","S","T",
    "U","V","W","X","Y","Z","del","nothing","space"
]

IMG_SIZE = 64

cap = cv2.VideoCapture(0)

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

    cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)

    img = cv2.resize(roi, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img, verbose=0)

    label = classes[np.argmax(prediction)]

    cv2.putText(
        frame,
        f"Sign: {label}",
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )

    cv2.imshow("Sign Detection", frame)

    key = cv2.waitKey(1)

    if key == 27:
        break

cap.release()

cv2.destroyAllWindows()
