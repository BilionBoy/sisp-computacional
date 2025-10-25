from fastapi import FastAPI, File, UploadFile
from ultralytics import YOLO
import cv2, numpy as np, base64, requests, time

app = FastAPI()

# Carrega modelo YOLOv8 (pré-treinado)
model = YOLO("yolov8n.pt")  # leve e rápido

# URL da API Rails (ajuste se o host for diferente)
RAILS_URL = "http://localhost:3000/api/ocorrencias_from_cv"

def encode_frame(frame):
    """Converte frame para base64 para envio"""
    _, buf = cv2.imencode(".jpg", frame)
    return base64.b64encode(buf).decode("utf-8")

@app.post("/detect/")
async def detect(file: UploadFile = File(...), camera_id: int = 0):
    """Recebe imagem, detecta objetos e envia para Rails"""
    img = cv2.imdecode(np.frombuffer(await file.read(), np.uint8), cv2.IMREAD_COLOR)
    results = model(img)[0]

    dets = [
        {
            "label": model.names[int(b.cls[0])],
            "confidence": float(b.conf[0]),
            "bbox": list(map(float, b.xyxy[0]))
        }
        for b in results.boxes if float(b.conf[0]) > 0.5
    ]

    birds = [d for d in dets if d["label"] in ("bird", "cat", "dog")]

    if birds:
        payload = {
            "camera_id": camera_id,
            "timestamp": time.time(),
            "detections": birds,
            "thumbnail_base64": encode_frame(img)
        }
        print(f"→ Enviando {birds[0]['label']} para Rails...")
        try:
            r = requests.post(RAILS_URL, json=payload)
            print("Resposta Rails:", r.status_code, r.text)
        except Exception as e:
            print("Falha ao enviar para Rails:", e)

    return {"detections": len(birds)}
