# Traffic Sign Detection System using YOLOv8

A real-time traffic sign detection system developed using Python, OpenCV, and a custom-trained YOLOv8 model.

## Features

* Real-time traffic sign detection from webcam
* Custom-trained YOLOv8 model
* Detection logging
* Screenshot capture support
* Video processing support
* Confidence score visualization
* FPS monitoring

## Technologies Used

* Python 3
* OpenCV
* Ultralytics YOLOv8
* NumPy

## Project Structure

```text
traffic-sign-project-public/
│
├── assets/
├── models/
│   └── traffic_sign_model.pt
├── src/
│   ├── detector.py
│   ├── logger.py
│   ├── utils.py
│   └── video_processor.py
│
├── config.py
├── gui.py
├── main.py
├── train.py
├── requirements.txt
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/BedirhanGokberk-A/traffic-sign-detection-yolov8.git
cd traffic-sign-detection-yolov8
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate virtual environment:

Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

## Model Training

The project includes a training script for custom traffic sign datasets.

```bash
python train.py
```

After training, the best model is saved automatically and can be placed in:

```text
models/traffic_sign_model.pt
```

## Results

The custom YOLOv8 model was trained on a traffic sign dataset containing multiple traffic sign categories and achieved successful real-time detection performance.

## Future Improvements

* GPU acceleration
* Traffic sign tracking
* Traffic sign classification dashboard
* Export detection statistics
* Advanced GUI improvements

## Author

Bedirhan Gökberk Altakhan
