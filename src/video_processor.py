import cv2
import time

from src.utils import draw_detections, save_screenshot


class VideoProcessor:
    def __init__(self, detector, logger, screenshot_dir):
        self.detector = detector
        self.logger = logger
        self.screenshot_dir = screenshot_dir

    def process(self, source=0, source_name="camera"):
        cap = cv2.VideoCapture(source)

        if not cap.isOpened():
            print("Kamera veya video açılamadı.")
            return

        prev_time = time.time()

        while True:
            ret, frame = cap.read()

            if not ret:
                print("Video bitti veya görüntü alınamadı.")
                break

            detections = self.detector.detect(frame)
            self.logger.log(source_name, detections)

            frame = draw_detections(frame, detections)

            current_time = time.time()
            fps = 1 / (current_time - prev_time)
            prev_time = current_time

            cv2.putText(
                frame,
                f"FPS: {fps:.2f}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 0, 0),
                2
            )

            cv2.imshow("Traffic Sign Detection YOLO", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == ord("s"):
                path = save_screenshot(frame, self.screenshot_dir)
                print(f"Ekran görüntüsü kaydedildi: {path}")

        cap.release()
        cv2.destroyAllWindows()