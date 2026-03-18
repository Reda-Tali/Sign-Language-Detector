import os
import cv2

# settings
data_dir = "data"
signs = ["D", "E", "H", "L", "O", "W", "R", "hello", "no", "thank_you", "yes"]
img_per_sign = 64

cam = cv2.VideoCapture(0)

if not cam.isOpened():
    print("Could not open camera.")
    raise SystemExit(1)

for sign in signs:
    save_folder = os.path.join(data_dir, sign)
    os.makedirs(save_folder, exist_ok=True)

    print("\n----------------------------")
    print("Now collecting for:", sign)
    print("Press q to start saving images")
    print("----------------------------")

# wait user press q
while True:
    ok, frame = cam.read()
    if not ok:
        print("Camera error while waiting to start.")
        break

    cv2.putText(frame,f"Show sign {sign} - press q",(20, 40),cv2.FONT_HERSHEY_SIMPLEX,0.9,(0, 255, 0),2,)
    cv2.imshow("Collect Data", frame)

    key = cv2.waitKey(25) & 0xFF
    if key == ord("q"):
        break
    if key == 27:
        print("Stopped by user.")
        cam.release()
        cv2.destroyAllWindows()
        raise SystemExit(0)

img_count = 0
while img_count < img_per_sign:
    ok, frame = cam.read()
    if not ok:
        print("Camera error while saving images.")
        break

    cv2.putText(
        frame,
        f"Saving {img_count + 1}/{img_per_sign}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 0, 0),
        2,
    )
    cv2.imshow("Collect Data", frame)

    file_path = os.path.join(save_folder, f"{img_count}.jpg")
    cv2.imwrite(file_path, frame)
    print("Saved:", file_path)
    img_count += 1

    # small delay
    key = cv2.waitKey(40) & 0xFF
    if key == 27:
        print("Stopped by user.")
        cam.release()
        cv2.destroyAllWindows()
        raise SystemExit(0)
        
cam.release()
cv2.destroyAllWindows()
print("Data collection finished.")