import cv2
import time
import threading
import customtkinter as ctk
from tkinter import filedialog
from PIL import Image, ImageTk

from config import (
    MODEL_PATH,
    CAMERA_SOURCE,
    CONFIDENCE_THRESHOLD,
    OUTPUT_CSV,
    SCREENSHOT_DIR
)

from src.detector import TrafficSignDetector
from src.logger import DetectionLogger
from src.utils import draw_detections, save_screenshot


class TrafficSignApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Traffic Sign Detection System")
        self.geometry("1400x820")
        self.minsize(1200, 720)

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")

        self.detector = TrafficSignDetector(
            MODEL_PATH,
            CONFIDENCE_THRESHOLD
        )
        self.logger = DetectionLogger(OUTPUT_CSV)

        self.cap = None
        self.running = False
        self.current_frame = None
        self.source_name = "camera"

        self.prev_time = time.time()
        self.start_time = None
        self.total_detections = 0

        self.create_layout()

    def create_layout(self):
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self.sidebar = ctk.CTkFrame(
            self,
            width=250,
            corner_radius=0,
            fg_color="#111827"
        )
        self.sidebar.grid(row=0, column=0, sticky="ns")
        self.sidebar.grid_propagate(False)

        self.main_area = ctk.CTkFrame(
            self,
            corner_radius=18,
            fg_color="#1F2937"
        )
        self.main_area.grid(row=0, column=1, sticky="nsew", padx=18, pady=18)

        self.main_area.grid_columnconfigure(0, weight=1)
        self.main_area.grid_rowconfigure(1, weight=1)

        self.logo_label = ctk.CTkLabel(
            self.sidebar,
            text="🚦",
            font=("Arial", 42)
        )
        self.logo_label.pack(pady=(30, 5))

        self.title_label = ctk.CTkLabel(
            self.sidebar,
            text="Traffic Sign\nDetection",
            font=("Arial", 28, "bold"),
            justify="center"
        )
        self.title_label.pack(pady=(0, 30))

        self.camera_button = ctk.CTkButton(
            self.sidebar,
            text="Kamera Başlat",
            height=44,
            font=("Arial", 15, "bold"),
            command=self.start_camera
        )
        self.camera_button.pack(padx=28, pady=8, fill="x")

        self.video_button = ctk.CTkButton(
            self.sidebar,
            text="Video Seç",
            height=44,
            font=("Arial", 15, "bold"),
            command=self.select_video
        )
        self.video_button.pack(padx=28, pady=8, fill="x")

        self.stop_button = ctk.CTkButton(
            self.sidebar,
            text="Durdur",
            height=44,
            font=("Arial", 15, "bold"),
            fg_color="#991B1B",
            hover_color="#7F1D1D",
            command=self.stop_detection
        )
        self.stop_button.pack(padx=28, pady=8, fill="x")

        self.screenshot_button = ctk.CTkButton(
            self.sidebar,
            text="Ekran Görüntüsü Al",
            height=44,
            font=("Arial", 15, "bold"),
            command=self.take_screenshot
        )
        self.screenshot_button.pack(padx=28, pady=8, fill="x")

        self.status_card = ctk.CTkFrame(
            self.sidebar,
            corner_radius=14,
            fg_color="#1F2937"
        )
        self.status_card.pack(padx=25, pady=(40, 15), fill="x")

        self.status_label = ctk.CTkLabel(
            self.status_card,
            text="Durum: Hazır",
            font=("Arial", 15, "bold")
        )
        self.status_label.pack(pady=(16, 5))

        self.info_label = ctk.CTkLabel(
            self.status_card,
            text="Model: YOLOv8\nCSV: detections.csv",
            font=("Arial", 13),
            text_color="#9CA3AF"
        )
        self.info_label.pack(pady=(0, 16))

        self.header = ctk.CTkFrame(
            self.main_area,
            height=78,
            corner_radius=16,
            fg_color="#2D3748"
        )
        self.header.grid(row=0, column=0, sticky="ew", padx=18, pady=(18, 12))
        self.header.grid_columnconfigure(0, weight=1)

        self.header_title = ctk.CTkLabel(
            self.header,
            text="Canlı Tespit Ekranı",
            font=("Arial", 26, "bold")
        )
        self.header_title.grid(row=0, column=0, padx=24, pady=20, sticky="w")

        self.fps_label = ctk.CTkLabel(
            self.header,
            text="FPS: 0.0",
            font=("Arial", 20, "bold")
        )
        self.fps_label.grid(row=0, column=1, padx=24, pady=20, sticky="e")

        self.video_container = ctk.CTkFrame(
            self.main_area,
            corner_radius=16,
            fg_color="#111827"
        )
        self.video_container.grid(row=1, column=0, sticky="nsew", padx=18, pady=12)
        self.video_container.grid_columnconfigure(0, weight=1)
        self.video_container.grid_rowconfigure(0, weight=1)

        self.video_label = ctk.CTkLabel(
            self.video_container,
            text="Kamera veya video başlatılmadı.",
            font=("Arial", 22),
            text_color="#9CA3AF"
        )
        self.video_label.grid(row=0, column=0, sticky="nsew", padx=15, pady=15)

        self.footer = ctk.CTkFrame(
            self.main_area,
            height=125,
            corner_radius=16,
            fg_color="#2D3748"
        )
        self.footer.grid(row=2, column=0, sticky="ew", padx=18, pady=(12, 18))
        self.footer.grid_propagate(False)

        self.stats_frame = ctk.CTkFrame(self.footer, fg_color="transparent")
        self.stats_frame.pack(fill="both", expand=True, padx=15, pady=15)

        self.stats_frame.grid_columnconfigure((0, 1, 2, 3), weight=1)

        self.last_detection_label = self.create_stat_card(
            self.stats_frame, "Son Tespit", "Yok", 0
        )

        self.confidence_label = self.create_stat_card(
            self.stats_frame, "Güven Skoru", "%0", 1
        )

        self.count_label = self.create_stat_card(
            self.stats_frame, "Bu Karede", "0 Nesne", 2
        )

        self.total_label = self.create_stat_card(
            self.stats_frame, "Toplam Tespit", "0", 3
        )

    def create_stat_card(self, parent, title, value, column):
        card = ctk.CTkFrame(
            parent,
            corner_radius=14,
            fg_color="#111827"
        )
        card.grid(row=0, column=column, padx=8, pady=5, sticky="nsew")

        title_label = ctk.CTkLabel(
            card,
            text=title,
            font=("Arial", 13),
            text_color="#9CA3AF"
        )
        title_label.pack(pady=(14, 3))

        value_label = ctk.CTkLabel(
            card,
            text=value,
            font=("Arial", 21, "bold")
        )
        value_label.pack(pady=(3, 14))

        return value_label

    def start_camera(self):
        self.start_detection(CAMERA_SOURCE, "camera")

    def select_video(self):
        file_path = filedialog.askopenfilename(
            title="Video Seç",
            filetypes=[
                ("Video Files", "*.mp4 *.avi *.mov *.mkv"),
                ("All Files", "*.*")
            ]
        )

        if file_path:
            self.start_detection(file_path, "video")

    def start_detection(self, source, source_name):
        self.stop_detection(reset_status=False)
        time.sleep(0.5)

        cap = cv2.VideoCapture(source)

        if not cap.isOpened():
            self.status_label.configure(text="Durum: Kaynak açılamadı")
            return

        self.cap = cap
        self.running = True
        self.source_name = source_name
        self.prev_time = time.time()
        self.start_time = time.time()
        self.total_detections = 0

        self.status_label.configure(text="Durum: Çalışıyor")
        self.total_label.configure(text="0")

        thread = threading.Thread(
            target=self.update_frame,
            args=(cap,),
            daemon=True
        )
        thread.start()

    def update_frame(self, cap):
        while self.running and cap.isOpened():
            ret, frame = cap.read()

            if not ret:
                break

            detections = self.detector.detect(frame)
            self.logger.log(self.source_name, detections)

            self.total_detections += len(detections)

            frame = draw_detections(frame, detections)

            current_time = time.time()
            fps = 1 / max(current_time - self.prev_time, 0.001)
            self.prev_time = current_time

            self.current_frame = frame.copy()

            if detections:
                best_detection = max(
                    detections,
                    key=lambda x: x["confidence"]
                )
                detected_name = best_detection["class_name"]
                confidence_text = f"%{best_detection['confidence'] * 100:.1f}"
            else:
                detected_name = "Yok"
                confidence_text = "%0"

            self.after(
                0,
                self.update_ui,
                frame,
                fps,
                detected_name,
                confidence_text,
                len(detections)
            )

        cap.release()

    def update_ui(self, frame, fps, detected_name, confidence_text, detection_count):
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        height, width, _ = frame.shape
        max_width = 1050
        max_height = 610

        scale = min(max_width / width, max_height / height)
        new_width = int(width * scale)
        new_height = int(height * scale)

        frame = cv2.resize(frame, (new_width, new_height))

        image = Image.fromarray(frame)
        photo = ImageTk.PhotoImage(image)

        self.video_label.configure(image=photo, text="")
        self.video_label.image = photo

        self.fps_label.configure(text=f"FPS: {fps:.1f}")
        self.last_detection_label.configure(text=detected_name)
        self.confidence_label.configure(text=confidence_text)
        self.count_label.configure(text=f"{detection_count} Nesne")
        self.total_label.configure(text=str(self.total_detections))

    def take_screenshot(self):
        if self.current_frame is None:
            self.status_label.configure(text="Durum: Görüntü yok")
            return

        save_screenshot(self.current_frame, SCREENSHOT_DIR)
        self.status_label.configure(text="Durum: Screenshot alındı")

    def stop_detection(self, reset_status=True):
        self.running = False

        old_cap = self.cap
        self.cap = None

        if old_cap is not None:
            old_cap.release()

        self.current_frame = None

        self.video_label.configure(
            image="",
            text="Kamera veya video başlatılmadı."
        )
        self.video_label.image = None

        self.fps_label.configure(text="FPS: 0.0")
        self.last_detection_label.configure(text="Yok")
        self.confidence_label.configure(text="%0")
        self.count_label.configure(text="0 Nesne")

        if reset_status:
            self.status_label.configure(text="Durum: Durduruldu")