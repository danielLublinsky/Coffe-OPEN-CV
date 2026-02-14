import cv2
import numpy as np
import time

cap = cv2.VideoCapture(0)
time.sleep(2) 

backSub = cv2.createBackgroundSubtractorMOG2(
    history=500,
    varThreshold=16,
    detectShadows=False
)

for _ in range(30):
    cap.read()


if not cap.isOpened():
    print("Error opening video file")
    exit()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.resize(frame, (640, 480))

    fg_mask = backSub.apply(frame)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (1, 1))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)

    motion_pixels = cv2.countNonZero(fg_mask)
    h, w = fg_mask.shape
    motion_ratio = motion_pixels / (h * w)

    if motion_ratio > 0.03 and motion_ratio != 1:
        print("🔥 COFFEE IS BOILING", motion_ratio)

    contours, hierarchy = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    frame_ct = cv2.drawContours(frame, contours, -1, (0, 255, 0), 2)


    cv2.imshow('Frame_final', frame_ct)
    cv2.imshow("Foreground Mask", fg_mask)

    if cv2.waitKey(1) & 0xFF == 27:   # ESC to quit
        break

cap.release()
cv2.destroyAllWindows()
