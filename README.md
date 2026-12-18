# 🚀 YOLOv5 Object Detection API

A deployed REST API for object detection in images — a YOLOv5s model I trained on a balanced ~60% subset of COCO, served with Flask and deployed on Railway.

**Capstone Project — NCT 2025.** Training pipeline and experiments live in the companion repo: [Object-Detection-Model](https://github.com/7efnawi/Object-Detection-Model).

## ✨ Highlights

- **Trained, not just downloaded** — YOLOv5s fine-tuned for 50+ epochs on ~60% of COCO, balanced across all 80 classes, on limited local hardware
- **Live deployment** — Railway-hosted API with Docker, ready to call
- **Background model loading** — the server answers health checks immediately while the model loads in a thread, so deploys don't fail on slow startup
- **Simple API** — one `POST /predict` with an image file returns classes, confidences, and bounding boxes

## 📊 Model

| | |
|---|---|
| Base model | YOLOv5s |
| Image size | 640×640 |
| Classes | 80 (COCO) |
| Dataset | ~60% of COCO, balanced across classes |
| Training | 50 epochs + additional training |
| mAP@0.5 | ~0.54+ |
| Precision | ~0.63 |
| Recall | ~0.47+ |

## 🛠 Tech Stack

Python · YOLOv5 (PyTorch) · Flask · Docker · Railway

## 🚀 Run Locally

```bash
git clone https://github.com/7efnawi/OD-Model.git
cd OD-Model
pip install -r requirements.txt
python app.py
```

Available at `http://localhost:8000`.

## 🔌 API

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Model status and app info |
| `/health` | GET | Health check |
| `/predict` | POST | Detect objects in an uploaded image (`multipart/form-data`, field `file`) |

```bash
curl -X POST -F "file=@path/to/image.jpg" https://od-model-production.up.railway.app/predict
```

```json
{
  "status": "success",
  "message": "Image processed successfully",
  "results": [
    {
      "class": 0,
      "confidence": 0.85,
      "name": "person",
      "xmin": 120.5, "ymin": 220.3,
      "xmax": 250.8, "ymax": 380.1
    }
  ]
}
```

## 📁 Project Structure

```
OD-Model/
├── app.py                  # Flask application (background model loading)
├── test_predict.py         # Prediction test script
├── best.pt                 # Trained model weights
├── MY_coco30_yolov5.yaml   # Custom dataset config
├── yolov5/                 # Embedded YOLOv5 library
├── Dockerfile              # Deployment image
└── railway.json            # Railway settings
```

## 🔧 Deployment Notes

Deployed on Railway via the included `Dockerfile` — link the repo and Railway builds and deploys automatically. Two issues worth knowing about, both solved in this codebase:

- **Health checks failing on startup** — fixed with background (threaded) model loading.
- **`No module named 'utils'`** — fixed by adding YOLOv5 paths to `sys.path` with a multi-stage import fallback.

## 📄 License

MIT
