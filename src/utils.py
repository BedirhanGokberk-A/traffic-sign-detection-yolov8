import cv2
import os
from datetime import datetime


def draw_detections(frame, detections):
    for detection in detections:
        x1, y1, x2, y2 = detection["box"]
        class_name = detection["class_name"]
        confidence = detection["confidence"]

        label = f"{class_name} {confidence:.2f}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            frame,
            label,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    return frame


def save_screenshot(frame, screenshot_dir):
    os.makedirs(screenshot_dir, exist_ok=True)

    filename = datetime.now().strftime("screenshot_%Y%m%d_%H%M%S.jpg")
    path = os.path.join(screenshot_dir, filename)

    cv2.imwrite(path, frame)
    return path