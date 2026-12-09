from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
import cv2
import numpy as np
from pathlib import Path

from smile_detection.vision.face_aligner import FaceAligner, AlignerConfig
from smile_detection.inference.predictor import SmilePredictor

app = FastAPI(title="Smile Detection API", version="1.0")

# لود کردن مدل و aligner در استارت‌آپ سرور
CHECKPOINT = "outputs/checkpoints/custom_cnn/best.pt"
predictor = SmilePredictor(Path(CHECKPOINT))
aligner = FaceAligner(AlignerConfig(static_image_mode=True, center_fallback=False))

@app.post("/predict")
async def predict_smile(file: UploadFile = File(...)):
    # خواندن تصویر آپلود شده
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if frame is None:
        return JSONResponse(status_code=400, content={"error": "Invalid image"})
    
    faces = aligner.process(frame)
    if not faces:
        return JSONResponse(status_code=404, content={"error": "No face detected"})
    
    results = []
    for face in faces:
        is_smile, prob = predictor.predict(face.image)
        results.append({
            "is_smiling": is_smile,
            "confidence": round(float(prob), 4),
            "bbox": face.bbox
        })
        
    return {"faces_detected": len(results), "results": results}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)