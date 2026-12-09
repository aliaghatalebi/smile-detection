import streamlit as st
import cv2
import tempfile
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import sys
from pathlib import Path

from smile_detection.vision.face_aligner import FaceAligner, AlignerConfig
from smile_detection.inference.predictor import SmilePredictor
from smile_detection.inference.temporal_smoother import EMASmoother
from smile_detection.inference.overlay import draw_face_overlay

src_dir = str(Path(__file__).resolve().parents[1] / "src")
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

st.set_page_config(page_title="Smile Analytics Pro", page_icon="😊", layout="wide")

st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stButton>button { width: 100%; border-radius: 10px; height: 3em; background-color: #4CAF50; color: white; font-weight: bold; }
    .metric-card { background-color: #ffffff; padding: 15px; border-radius: 10px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); text-align: center; }
    </style>
    """, unsafe_allow_html=True)

st.title("😊 Smile Analytics Dashboard (Pro Version)")
st.markdown("سیستم تحلیل هوشمند حالت چهره مبتنی بر یادگیری عمیق")

st.sidebar.header("⚙️ تنظیمات سیستم")
threshold = st.sidebar.slider("آستانه تشخیص (Threshold)", 0.1, 0.9, 0.65, 0.05)
use_gradcam = st.sidebar.checkbox("فعال‌سازی Grad-CAM (نقشه حرارتی)")
model_choice = st.sidebar.selectbox("انتخاب مدل", ["custom_cnn", "mobilenetv3"])
checkpoint_path = f"outputs/checkpoints/{model_choice}/best.pt"

tab_video, tab_webcam, tab_image, tab_about = st.tabs(["🎥 پردازش ویدیو", "📸 وب‌کم زنده", "🖼️ تحلیل عکس", "ℹ️ درباره پروژه"])

with tab_video:
    uploaded_file = st.file_uploader("یک ویدیو آپلود کنید (mp4, avi, mov)", type=["mp4", "avi", "mov"])
    
    if uploaded_file is not None:
        if st.button("شروع پردازش ویدیو 🚀"):
            with st.spinner("در حال پردازش ویدیو..."):
                tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
                tfile.write(uploaded_file.read())
                
                predictor = SmilePredictor(checkpoint_path)
                predictor.threshold = threshold
                aligner = FaceAligner(AlignerConfig(static_image_mode=False, center_fallback=False))
                smoother = EMASmoother(alpha=0.4)
                
                cap = cv2.VideoCapture(tfile.name)
                fps = cap.get(cv2.CAP_PROP_FPS) or 30
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                
                out_temp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
                writer = cv2.VideoWriter(out_temp.name, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
                
                st_frame = st.empty()
                progress_bar = st.progress(0)
                
                stats_data = []
                frame_count = 0
                
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret: break
                    frame_count += 1
                    
                    faces = aligner.process(frame)
                    frame_smile_probs = []
                    
                    for face in faces:
                        if use_gradcam:
                            is_smile, prob, cam_img = predictor.predict_with_cam(face.image)
                            x1, y1, x2, y2 = face.bbox
                            frame[y1:y2, x1:x2] = cv2.resize(cam_img, (x2-x1, y2-y1))
                        else:
                            is_smile, prob = predictor.predict(face.image)
                        
                        smooth_prob = smoother.update(prob)
                        frame_smile_probs.append(smooth_prob)
                        draw_face_overlay(frame, face.bbox, smooth_prob >= predictor.threshold, smooth_prob)
                    
                    if frame_smile_probs:
                        avg_prob = np.mean(frame_smile_probs)
                        stats_data.append({"frame": frame_count, "time_sec": frame_count/fps, "smile_prob": avg_prob})
                    
                    writer.write(frame)
                    
                    if frame_count % 5 == 0:
                        st_frame.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB")
                        progress_bar.progress(min(frame_count / total_frames, 1.0))
                        
                cap.release()
                writer.release()
                aligner.close()
                
                st.success("✅ پردازش با موفقیت انجام شد!")
                
                col1, col2 = st.columns(2)
                with col1:
                    st.video(out_temp.name)
                    with open(out_temp.name, "rb") as f:
                        st.download_button("⬇️ دانلود ویدیوی خروجی", f, file_name=f"{model_choice}_output.mp4")
                
                with col2:
                    st.subheader("📊 تحلیل آماری")
                    if stats_data:
                        df = pd.DataFrame(stats_data)
                        smiling_frames = df[df["smile_prob"] >= threshold]
                        percent_smiling = (len(smiling_frames) / len(df)) * 100
                        avg_confidence = df["smile_prob"].mean() * 100
                        
                        m1, m2 = st.columns(2)
                        m1.metric("درصد زمان لبخند", f"{percent_smiling:.1f}%")
                        m2.metric("میانگین اطمینان مدل", f"{avg_confidence:.1f}%")
                        
                        st.markdown("**روند احتمال لبخند در طول ویدیو:**")
                        st.line_chart(df.set_index("time_sec")["smile_prob"], color="#4CAF50")
                        
                        csv = df.to_csv(index=False).encode('utf-8')
                        st.download_button("⬇️ دانلود گزارش داده‌ها (CSV)", csv, "smile_analytics.csv", "text/csv")
                    else:
                        st.warning("هیچ چهره‌ای در ویدیو پیدا نشد.")

with tab_image:
    st.subheader("تحلیل حالت چهره در عکس")
    img_file = st.file_uploader("یک عکس آپلود کنید", type=["jpg", "jpeg", "png"])
    
    if img_file is not None:
        file_bytes = np.asarray(bytearray(img_file.read()), dtype=np.uint8)
        image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        
        col1, col2 = st.columns(2)
        with col1:
            st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), caption="تصویر اصلی", width="stretch")
            
        if st.button("تحلیل عکس", key="btn_image"):
            predictor = SmilePredictor(checkpoint_path)
            predictor.threshold = threshold
            aligner = FaceAligner(AlignerConfig(static_image_mode=True, center_fallback=False))
            
            faces = aligner.process(image_bgr)
            if faces:
                for face in faces:
                    if use_gradcam:
                        is_smile, prob, cam_img = predictor.predict_with_cam(face.image)
                    else:
                        is_smile, prob = predictor.predict(face.image)
                        cam_img = None
                        
                    draw_face_overlay(image_bgr, face.bbox, is_smile, prob)
                    
                with col2:
                    st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), caption="نتیجه تشخیص")
                    
                if use_gradcam and cam_img is not None:
                    st.image(cv2.cvtColor(cam_img, cv2.COLOR_BGR2RGB), caption="نقشه حرارتی Grad-CAM")
                
                st.json({"faces_detected": len(faces), "is_smiling": is_smile, "confidence": round(float(prob), 4)})
            else:
                st.error("چهره‌ای در تصویر پیدا نشد!")
            aligner.close()

with tab_about:
    st.markdown("""
    ### درباره این پروژه
    این سامانه با استفاده از شبکه‌های عصبی کانولوشنی (CNN) و تکنیک‌های پردازش تصویر، حالت چهره (لبخند/بدون لبخند) را در ویدیو و تصویر تشخیص می‌دهد.
    
    **ویژگی‌های کلیدی:**
    - استفاده از دیتاست **GENKI-4K** (۴۰۰۰ تصویر)
    - تراز چهره (Face Alignment) با **MediaPipe**
    - آموزش دو مدل: **Custom CNN** و **MobileNetV3 (Transfer Learning)**
    - هموارسازی زمانی (EMA) برای جلوگیری از پرش برچسب‌ها
    - توضیح‌پذیری مدل با **Grad-CAM**
    - معماری Backend با **FastAPI**
    
    **منابع:**
    - [The MPLab GENKI-4K Dataset](http://mplab.ucsd.edu)
    """)

with tab_webcam:
    st.subheader("تشخیص زنده لبخند با وب‌کم")
    st.write("روی دکمه زیر کلیک کنید تا عکس بگیرید. مدل بلافاصله حالت چهره شما را تحلیل می‌کند.")
    
    img_file_buffer = st.camera_input("دوربین")
    
        if img_file_buffer is not None:
        bytes_data = img_file_buffer.getvalue()
        image_bgr = cv2.imdecode(np.frombuffer(bytes_data, np.uint8), cv2.IMREAD_COLOR)
        
        predictor = SmilePredictor(checkpoint_path)
        predictor.threshold = threshold
        aligner = FaceAligner(AlignerConfig(static_image_mode=True, center_fallback=False))
        
        faces = aligner.process(image_bgr)
        if faces:
            for face in faces:
                if use_gradcam:
                    is_smile, prob, cam_img = predictor.predict_with_cam(face.image)
                else:
                    is_smile, prob = predictor.predict(face.image)
                    cam_img = None
                    
                draw_face_overlay(image_bgr, face.bbox, is_smile, prob)
                
            st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), caption="نتیجه تحلیل")
            
            if use_gradcam and cam_img is not None:
                st.image(cv2.cvtColor(cam_img, cv2.COLOR_BGR2RGB), caption="نقشه حرارتی Grad-CAM")
            
            if is_smile:
                st.balloons() 
                st.success("شما لبخند زده‌اید! 😊")
            else:
                st.warning("حالت عادی تشخیص داده شد. 😐")
        else:
            st.error("چهره‌ای پیدا نشد. لطفاً به دوربین نگاه کنید.")
        aligner.close()
