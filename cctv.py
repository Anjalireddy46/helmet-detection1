from ultralytics import YOLO
import cv2
from playsound import playsound
import threading

# Load trained model
model = YOLO("runs/detect/train22/weights/best.pt")

cap = cv2.VideoCapture(0)

alarm_playing = False

import winsound

def play_alarm():
    global alarm_playing
    alarm_playing = True
    winsound.Beep(1000, 500)  # frequency, duration
    alarm_playing = False

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, verbose=False)

    no_helmet_detected = False

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            if cls == 0:  # With Helmet
                color = (0, 255, 0)
                label = "Helmet"
            else:  # Without Helmet
                color = (0, 0, 255)
                label = "NO HELMET!"
                no_helmet_detected = True

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{label} {conf:.2f}",
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, color, 2)

    # Play alarm if no helmet detected
    if no_helmet_detected and not alarm_playing:
        threading.Thread(target=play_alarm).start()

    cv2.imshow("Helmet Detection CCTV", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
