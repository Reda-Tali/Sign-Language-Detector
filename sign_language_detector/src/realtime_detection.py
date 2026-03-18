import cv2
import numpy as np
import tensorflow as tf

model_path = "sign_language_model.h5"
class_names = ["D", "E", "H", "L", "O", "W", "R", "hello", "no", "thank_you", "yes"]
img_size = 64

def add_sign_to_text(current_text, sign_label):
    # if sign is word, add space after
    word_signs = ["hello", "no", "thank_you", "yes"]
    if sign_label in word_signs:
        return current_text + sign_label + " "

    # if sign is letter
    return current_text + sign_label

print("Loading model...")
model = tf.keras.models.load_model(model_path)
print("Model loaded.")

cam = cv2.VideoCapture(0)
if not cam.isOpened():
    print("Could not open camera.")
    raise SystemExit(1)

typed_text = ""

print("Press A to add current sign")
print("Press S to add space")
print("Press B to remove last character")
print("Press C to clear text")
print("Press ESC to stop")

while True:
    try:
        ok, frame = cam.read()
        if not ok:
            print("Camera read failed.")
            break

        # mirror camera
        frame = cv2.flip(frame, 1)

        # make input for model
        small = cv2.resize(frame, (img_size, img_size))
        small = small.astype("float32") / 255.0
        x = np.expand_dims(small, axis=0)

        # model output
        probs = model(x, training=False).numpy()[0]
        best_i = int(np.argmax(probs))
        label = class_names[best_i]
        conf = float(probs[best_i])

        cv2.putText(frame, "Prediction: " + label, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, f"Confidence: {conf:.2f}", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.putText(frame, "Text: " + typed_text, (20, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        cv2.putText(frame, "A:add S:space B:backspace C:clear", (20, 165), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 2)
        cv2.imshow("Realtime Sign Detection", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("a"):
            typed_text = add_sign_to_text(typed_text, label)
            print("Current text:", typed_text)
        elif key == ord("s"):
            typed_text += " "
        elif key == ord("b"):
            typed_text = typed_text[:-1]
        elif key == ord("c"):
            typed_text = ""
        elif key == 27:
            break
    except KeyboardInterrupt:
        print("Stopped by keyboard interrupt.")
        break

cam.release()
cv2.destroyAllWindows()
print("Final text:", typed_text)