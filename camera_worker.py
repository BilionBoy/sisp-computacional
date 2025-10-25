import cv2
from ultralytics import YOLO

VIDEO_PATH = "passaros.mp4"
MODEL_PATH = "yolov8n.pt"

print("Carregando vídeo...")
cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print("ERRO: Não foi possível abrir o vídeo:", VIDEO_PATH)
    exit(1)

print("Carregando modelo YOLO...")
model = YOLO(MODEL_PATH)

print("Iniciando detecção em tempo real...")
print("Pressione 'q' para sair")

WINDOW_NAME = "YOLO - Detecção de Pássaros"
cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

while True:
    ret, frame = cap.read()
    
    # Se o vídeo acabou, reinicia
    if not ret:
        print("Vídeo terminou, reiniciando...")
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        continue
    
    results = model(frame, verbose=False)[0]
    
    # Desenha as caixas se houver detecções
    for box in results.boxes:
        label = model.names[int(box.cls[0])]
        
        if label == "bird":
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            confidence = float(box.conf[0])
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
            
            text = f"{label} {confidence:.2f}"
            (text_width, text_height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - text_height - 10), (x1 + text_width, y1), (0, 0, 0), -1)
            cv2.putText(frame, text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    cv2.imshow(WINDOW_NAME, frame)
    
    key = cv2.waitKey(30) & 0xFF
    if key == ord('q'):
        print("Encerrando...")
        break

# Libera recursos
cap.release()
cv2.destroyAllWindows()
print("Fim da execução")
