from ultralytics import YOLO
import os


def main():
    # YOLO başlangıç modeli
    model = YOLO("yolov8n.pt")

    # Dataset ayar dosyası
    data_yaml_path = "dataset/data.yaml"

    if not os.path.exists(data_yaml_path):
        print("HATA: dataset/data.yaml bulunamadı.")
        print("Dataset klasör yapısını kontrol et.")
        return

    model.train(
        data=data_yaml_path,
        epochs=50,
        imgsz=640,
        batch=8,
        name="traffic_sign_train",
        device=0
    )

    print("\nEğitim tamamlandı.")
    print("Model burada oluşacak:")
    print("runs/detect/traffic_sign_train/weights/best.pt")


if __name__ == "__main__":
    main()