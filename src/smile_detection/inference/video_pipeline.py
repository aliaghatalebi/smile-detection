import cv2
import time
from pathlib import Path

from smile_detection.vision.face_aligner import FaceAligner, AlignerConfig
from smile_detection.inference.predictor import SmilePredictor
from smile_detection.inference.temporal_smoother import EMASmoother
from smile_detection.inference.overlay import draw_face_overlay

def run_video(source: str | int, predictor: SmilePredictor, output_path: Path | None = None):
    cap = cv2.VideoCapture(source, cv2.CAP_DSHOW) if source == 0 else cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Error: Could not open video source {source}")
        return

    aligner = FaceAligner(AlignerConfig(static_image_mode=False, center_fallback=False))
    smoother = EMASmoother(alpha=0.4)
    
    writer = None
    if output_path:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (w, h))

    prev_time = cv2.getTickCount()
    fps_display = 0
    show_gradcam = False 

    print("Controls: 'q' to quit | 'g' to toggle Grad-CAM")
    window_name = "Smile Detection"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        curr_time = cv2.getTickCount()
        time_diff = (curr_time - prev_time) / cv2.getTickFrequency()
        prev_time = curr_time
        if time_diff > 0:
            fps_display = 1.0 / time_diff

        faces = aligner.process(frame)
        
        if not faces:
            smoother.reset() 
            
        for face in faces:
            if show_gradcam:
                is_smile, prob, cam_img = predictor.predict_with_cam(face.image)
                x1, y1, x2, y2 = face.bbox
                frame[y1:y2, x1:x2] = cv2.resize(cam_img, (x2-x1, y2-y1))
            else:
                is_smile, prob = predictor.predict(face.image)
                
            smooth_prob = smoother.update(prob)
            final_is_smile = smooth_prob >= predictor.threshold
            
            draw_face_overlay(frame, face.bbox, final_is_smile, smooth_prob)

        status_text = "Grad-CAM: ON" if show_gradcam else "Grad-CAM: OFF"
        cv2.putText(frame, f"FPS: {fps_display:.1f} | {status_text}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        if writer:
            writer.write(frame)

        cv2.imshow(window_name, frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
            break
        elif key == ord('g'):
            show_gradcam = not show_gradcam

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    aligner.close()