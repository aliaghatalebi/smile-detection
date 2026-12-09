import cv2
import numpy as np

def draw_face_overlay(
    frame: np.ndarray, 
    bbox: tuple[int, int, int, int], 
    is_smiling: bool, 
    prob: float
) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    
    color = (0, 255, 0) if is_smiling else (0, 0, 255)
    label = "Smile!" if is_smiling else "Neutral"
    
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    
    text = f"{label} ({prob*100:.0f}%)"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 10, y1), color, -1)
    
    cv2.putText(frame, text, (x1 + 5, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    return frame