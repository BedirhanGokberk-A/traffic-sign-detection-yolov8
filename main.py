import os

from src.detector import TrafficSignDetector
from src.logger import DetectionLogger
from src.video_processor import VideoProcessor


def main():
    model_path = "models/traffic_sign_model.pt"
    log_path = "outputs/detections.csv"
    screenshot_dir = "outputs/screenshots"

    os.makedirs("outputs", exist_ok=True)
    os.makedirs(screenshot_dir, exist_ok=True)

    if not os.path.exists(model_path):
        print("Model dosyası bulunamadı.")
        print(f"Beklenen konum: {model_path}")
        return

    detector = TrafficSignDetector(
        model_path=model_path,
        confidence_threshold=0.40
    )

    logger = DetectionLogger(log_path)

    processor = VideoProcessor(
        detector=detector,
        logger=logger,
        screenshot_dir=screenshot_dir
    )

    processor.process(source=0, source_name="camera")


if __name__ == "__main__":
    main()