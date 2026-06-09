import os
import pandas as pd
from datetime import datetime


class DetectionLogger:
    def __init__(self, csv_path):
        self.csv_path = csv_path
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)

        if not os.path.exists(csv_path):
            df = pd.DataFrame(columns=[
                "datetime",
                "source",
                "class_name",
                "confidence",
                "x1",
                "y1",
                "x2",
                "y2"
            ])
            df.to_csv(csv_path, index=False)

    def log(self, source, detections):
        rows = []

        for detection in detections:
            x1, y1, x2, y2 = detection["box"]

            rows.append({
                "datetime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "source": source,
                "class_name": detection["class_name"],
                "confidence": round(detection["confidence"], 2),
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2
            })

        if rows:
            df = pd.DataFrame(rows)
            df.to_csv(self.csv_path, mode="a", header=False, index=False)