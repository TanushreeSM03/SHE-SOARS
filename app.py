"""
SheSoars - Multimodal Weather Analysis Using Computer Vision and Audio Processing
Streamlit Interactive Academic Prototype
"""

import os
import io
import glob
import numpy as np
import pandas as pd
import cv2
from PIL import Image
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import librosa

# SheSoars package modules
from image_processing import process_image
from image_processing.preprocessing import load_image
from audio_processing import process_audio
from audio_processing.preprocessing import load_audio
from models.image_model import predict_image, IMAGE_CLASSES, MODEL_WEIGHTS_PATH
from models.audio_model import predict_audio, AUDIO_CLASSES, AUDIO_MODEL_PATH
from models.fusion import fuse_multimodal, UNIFIED_CLASSES

# Set Streamlit Page Configuration
st.set_page_config(
    page_title="SheSoars | Multimodal Weather Analysis",
    page_icon="🌤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for modern styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: #1E3A8A;
        margin-bottom: 0.1rem;
    }
    .sub-title {
        font-size: 1.1rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .card {
        background-color: #F8FAFC;
        border-radius: 10px;
        padding: 20px;
        border: 1px solid #E2E8F0;
        margin-bottom: 15px;
    }
    .status-agree {
        background-color: #ECFDF5;
        color: #065F46;
        padding: 8px 16px;
        border-radius: 8px;
        font-weight: 700;
        display: inline-block;
        border: 1px solid #A7F3D0;
    }
    .status-disagree {
        background-color: #FEF2F2;
        color: #991B1B;
        padding: 8px 16px;
        border-radius: 8px;
        font-weight: 700;
        display: inline-block;
        border: 1px solid #FECACA;
    }
    .status-single {
        background-color: #EFF6FF;
        color: #1E40AF;
        padding: 8px 16px;
        border-radius: 8px;
        font-weight: 700;
        display: inline-block;
        border: 1px solid #BFDBFE;
    }
    .badge-demo {
        background-color: #FFFBEB;
        color: #B45309;
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 0.85rem;
        font-weight: 600;
        border: 1px solid #FDE68A;
    }
    .badge-trained {
        background-color: #ECFDF5;
        color: #047857;
        padding: 4px 10px;
        border-radius: 6px;
        font-size: 0.85rem;
        font-weight: 600;
        border: 1px solid #A7F3D0;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #1E293B;
    }
</style>
""", unsafe_allow_html=True)

# Session State Initialization
if "image_result" not in st.session_state:
    st.session_state.image_result = None
if "audio_result" not in st.session_state:
    st.session_state.audio_result = None
if "fusion_result" not in st.session_state:
    st.session_state.fusion_result = None

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_IMG_DIR = os.path.join(BASE_DIR, "sample_data", "images")
SAMPLE_AUD_DIR = os.path.join(BASE_DIR, "sample_data", "audio")
CSV_DATASET_PATH = os.path.join(BASE_DIR, "sample_data", "SheSoars_multimodal_weather_dataset.csv")
XLSX_DATASET_PATH = os.path.join(BASE_DIR, "sample_data", "SheSoars_multimodal_weather_dataset.xlsx")

# Sidebar
st.sidebar.markdown("## 🌦️ SheSoars")
st.sidebar.markdown("**Multimodal Weather Intelligence**")
nav_choice = st.sidebar.radio(
    "Navigation",
    ["1. Home", "2. Image Analysis", "3. Audio Analysis", "4. Multimodal Fusion", "5. Final Assessment", "6. About"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### ⚙️ Global Settings")
force_demo = st.sidebar.checkbox("Force Prototype Demo Mode", value=False, help="Forces rule-based heuristic inference instead of trained models.")

has_image_weights = os.path.exists(MODEL_WEIGHTS_PATH)
has_audio_weights = os.path.exists(AUDIO_MODEL_PATH)

st.sidebar.markdown("### 🧠 Model Status")
st.sidebar.write(f"Vision (MobileNetV2): {'✅ Trained' if has_image_weights else '⚠️ Demo Fallback'}")
st.sidebar.write(f"Audio (Librosa ML): {'✅ Trained' if has_audio_weights else '⚠️ Demo Fallback'}")

st.sidebar.markdown("---")
st.sidebar.markdown("### 📥 Dataset Export")
if os.path.exists(CSV_DATASET_PATH):
    with open(CSV_DATASET_PATH, "rb") as f:
        st.sidebar.download_button("Download Dataset (CSV)", f, file_name="SheSoars_multimodal_weather_dataset.csv", mime="text/csv")
if os.path.exists(XLSX_DATASET_PATH):
    with open(XLSX_DATASET_PATH, "rb") as f:
        st.sidebar.download_button("Download Dataset (Excel)", f, file_name="SheSoars_multimodal_weather_dataset.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


# Helper: plotting class probabilities
def plot_probabilities(prob_dict: dict, title: str):
    df_prob = pd.DataFrame(list(prob_dict.items()), columns=["Category", "Probability"])
    df_prob["Percentage"] = df_prob["Probability"] * 100
    fig = px.bar(
        df_prob,
        x="Percentage",
        y="Category",
        orientation="h",
        text=df_prob["Percentage"].apply(lambda v: f"{v:.1f}%"),
        color="Category",
        color_discrete_sequence=px.colors.qualitative.Safe,
        title=title
    )
    fig.update_layout(xaxis_range=[0, 100], showlegend=False, margin=dict(l=20, r=20, t=35, b=20), height=260)
    fig.update_xaxes(title="Confidence (%)")
    fig.update_yaxes(title="")
    return fig


# ========================================================
# 1. HOME PAGE
# ========================================================
if nav_choice == "1. Home":
    st.markdown('<div class="main-title">SheSoars</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Multimodal Weather Analysis Using Computer Vision and Audio Processing</div>', unsafe_allow_html=True)

    st.info("💡 **Academic Review Prototype:** This system fuses two asynchronous environmental modalities (visual imagery and acoustic audio) into a unified, explainable weather assessment.")

    st.markdown("### 🔄 End-to-End System Workflow")
    st.markdown("""
    ```
    ┌─────────────────────────┐          ┌─────────────────────────┐
    │   INPUT 1: WEATHER IMAGE │          │ INPUT 2: WEATHER AUDIO  │
    └───────────┬─────────────┘          └───────────┬─────────────┘
                │                                    │
                ▼                                    ▼
       Image Preprocessing                  Audio Noise Reduction
                │                                    │
                ▼                                    ▼
       Image Enhancement                    Feature Extraction
       (CLAHE + Sharpen)                    (MFCC + Mel + Spectral)
                │                                    │
                ▼                                    ▼
       Precipitation Region                 Acoustic Classifier
       Detection (Streaks)                  (Librosa Feature Engine)
                │                                    │
                ▼                                    ▼
       Vision Classification                Audio Classification
       (MobileNetV2 / Heuristic)            (Ensemble / Heuristic)
                │                                    │
                └─────────────────┬──────────────────┘
                                  ▼
                     MULTIMODAL FUSION ENGINE
                     (Weighted Confidence Fusion)
                                  │
                                  ▼
                       FINAL WEATHER ASSESSMENT
                       • Unified Weather Condition
                       • Combined Confidence Score
                       • Modality Agreement / Disagreement
                       • Transparent Physical Explanation
    ```
    """)

    st.markdown("### 🚀 Quick Start Instructions")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        **1. Image Analysis**
        - Upload a sky/weather photo (or pick a sample).
        - Inspect denoising, CLAHE enhancement, and streak detection.
        - Run vision inference.
        """)
    with col2:
        st.markdown("""
        **2. Audio Analysis**
        - Upload an environmental sound file (or pick a sample).
        - Listen and inspect the waveform and Mel spectrogram.
        - Run acoustic inference.
        """)
    with col3:
        st.markdown("""
        **3. Multimodal Fusion**
        - Adjust modality fusion weights.
        - Combine evidence and observe agreement/disagreement.
        - Review the Final Weather Assessment.
        """)

    st.markdown("---")
    st.markdown("### 📊 Active Dataset & Model Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Image Categories", "4 (Clear, Cloudy, Rain, Storm)")
    c2.metric("Audio Categories", "4 (Clear, Wind, Rain, Thunder)")
    c3.metric("Vision Model", "MobileNetV2" if has_image_weights and not force_demo else "Demo Fallback")
    c4.metric("Audio Model", "Librosa + Ensemble" if has_audio_weights and not force_demo else "Demo Fallback")


# ========================================================
# 2. IMAGE ANALYSIS
# ========================================================
elif nav_choice == "2. Image Analysis":
    st.markdown('<div class="main-title">Image Analysis Module</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Computer vision preprocessing, enhancement, precipitation detection, and classification.</div>', unsafe_allow_html=True)

    input_method = st.radio("Select Image Source:", ["Use Pre-Generated Sample Image", "Upload New Image (PNG, JPG, JPEG)"], horizontal=True)

    selected_image_input = None
    if input_method == "Use Pre-Generated Sample Image":
        sample_files = glob.glob(os.path.join(SAMPLE_IMG_DIR, "*.jpg"))
        if sample_files:
            file_names = [os.path.basename(f) for f in sample_files]
            chosen_name = st.selectbox("Choose Sample Image:", file_names)
            selected_image_input = os.path.join(SAMPLE_IMG_DIR, chosen_name)
        else:
            st.warning("No sample images found. Please upload an image.")
    else:
        uploaded_file = st.file_uploader("Upload Weather Image", type=["png", "jpg", "jpeg"])
        if uploaded_file is not None:
            selected_image_input = uploaded_file.read()

    if selected_image_input is not None:
        try:
            # Process Image Pipeline
            with st.spinner("Processing image through vision pipeline..."):
                result = predict_image(selected_image_input, force_demo=force_demo)
                st.session_state.image_result = result

            st.success("✅ Image Pipeline Execution Complete!")

            # Mode Banner
            mode = result.get("mode", "DEMO MODE")
            if mode == "DEMO MODE":
                st.markdown('<span class="badge-demo">⚠️ DEMO MODE: Feature-based rule engine</span>', unsafe_allow_html=True)
                st.caption("Predictions are for academic demonstration and do not represent scientifically certified meteorological segmentation.")
            else:
                st.markdown('<span class="badge-trained">✅ TRAINED MODEL MODE: MobileNetV2 CNN</span>', unsafe_allow_html=True)
                st.caption("Predictions generated by fine-tuned MobileNetV2 neural network.")

            # Image Columns Display
            st.markdown("#### Visual Transformations")
            col1, col2, col3 = st.columns(3)

            # Original
            raw_bgr = load_image(selected_image_input)
            col1.image(cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB), caption="1. Original Image", use_container_width=True)

            # Processed / Enhanced
            col2.image(cv2.cvtColor(result["processed_image"], cv2.COLOR_BGR2RGB), caption="2. Processed & Enhanced (CLAHE + Bilateral)", use_container_width=True)

            # Precipitation Detection
            col3.image(cv2.cvtColor(result["precipitation_region"], cv2.COLOR_BGR2RGB), caption="3. Detected Precipitation Regions", use_container_width=True)

            st.caption("ℹ️ *Precipitation region detection uses directional morphological edge gradients to highlight candidate streaks/droplets.*")

            # Metrics and Prediction Card
            st.markdown("---")
            mcol1, mcol2 = st.columns([1, 1.2])

            with mcol1:
                st.markdown("#### Vision Inference Results")
                pred = result["prediction"]
                conf = result["confidence"]
                st.metric(label="Predicted Weather Class", value=pred)
                st.metric(label=f"Confidence ({result.get('confidence_label', 'Score')})", value=f"{conf * 100:.1f}%")

                st.markdown("##### Extracted Image Features")
                feats = result.get("image_features", {})
                st.write(f"- **Candidate Rain Streaks:** {feats.get('candidate_streak_count', 0)}")
                st.write(f"- **Precipitation Coverage:** {feats.get('precipitation_coverage_pct', 0.0)}%")
                st.write(f"- **Mean Brightness:** {feats.get('mean_brightness', 0.0)} / 255")
                st.write(f"- **Mean Saturation:** {feats.get('mean_saturation', 0.0)} / 255")
                st.write(f"- **Laplacian Sharpness:** {feats.get('laplacian_sharpness', 0.0)}")

            with mcol2:
                fig = plot_probabilities(result["probabilities"], "Class Probability Distribution (Vision)")
                st.plotly_chart(fig, use_container_width=True)

        except Exception as e:
            st.error(f"❌ Error processing image: {str(e)}")
    else:
        st.info("👆 Please select or upload an image to begin visual analysis.")


# ========================================================
# 3. AUDIO ANALYSIS
# ========================================================
elif nav_choice == "3. Audio Analysis":
    st.markdown('<div class="main-title">Audio Analysis Module</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Librosa acoustic preprocessing, noise reduction, spectral feature extraction, and classification.</div>', unsafe_allow_html=True)

    input_method = st.radio("Select Audio Source:", ["Use Pre-Generated Sample Audio", "Upload New Audio (WAV, MP3)"], horizontal=True)

    selected_audio_input = None
    if input_method == "Use Pre-Generated Sample Audio":
        sample_files = glob.glob(os.path.join(SAMPLE_AUD_DIR, "*.wav"))
        if sample_files:
            file_names = [os.path.basename(f) for f in sample_files]
            chosen_name = st.selectbox("Choose Sample Audio:", file_names)
            selected_audio_input = os.path.join(SAMPLE_AUD_DIR, chosen_name)
        else:
            st.warning("No sample audio found. Please upload a WAV file.")
    else:
        uploaded_file = st.file_uploader("Upload Environmental Audio", type=["wav", "mp3"])
        if uploaded_file is not None:
            selected_audio_input = uploaded_file.read()

    if selected_audio_input is not None:
        try:
            with st.spinner("Extracting Librosa features and analyzing audio..."):
                result = predict_audio(selected_audio_input, force_demo=force_demo)
                st.session_state.audio_result = result

            st.success("✅ Audio Pipeline Execution Complete!")

            # Mode Banner
            mode = result.get("mode", "DEMO MODE")
            if mode == "DEMO MODE":
                st.markdown('<span class="badge-demo">⚠️ DEMO MODE: Acoustic heuristic rule engine</span>', unsafe_allow_html=True)
                st.caption("Acoustic predictions are for academic prototype evaluation.")
            else:
                st.markdown('<span class="badge-trained">✅ TRAINED MODEL MODE: Librosa + Ensemble ML Classifier</span>', unsafe_allow_html=True)
                st.caption("Predictions generated by trained acoustic feature classifier.")

            pipe_data = result["audio_pipeline_data"]
            sr = pipe_data["sample_rate"]
            norm_y = pipe_data["processed_waveform"]

            # Audio Player
            st.markdown("#### Audio Playback")
            if isinstance(selected_audio_input, str):
                st.audio(selected_audio_input)
            else:
                st.audio(selected_audio_input, format="audio/wav")

            # Waveform and Spectrogram Visualizations
            st.markdown("#### Acoustic Visualizations")
            col1, col2 = st.columns(2)

            with col1:
                # Waveform Plot using Plotly
                times = np.linspace(0, len(norm_y) / sr, num=min(len(norm_y), 1500))
                sub_y = norm_y[::max(1, len(norm_y) // 1500)][:len(times)]
                fig_wave = go.Figure()
                fig_wave.add_trace(go.Scatter(x=times, y=sub_y, mode='lines', line=dict(color='#2563EB', width=1.5)))
                fig_wave.update_layout(title="Audio Waveform (Normalized Amplitude)", xaxis_title="Time (s)", yaxis_title="Amplitude", height=280, margin=dict(l=20, r=20, t=35, b=20))
                st.plotly_chart(fig_wave, use_container_width=True)

            with col2:
                # Mel Spectrogram Heatmap using Plotly
                mel_db = pipe_data["mel_spectrogram"]
                fig_mel = px.imshow(
                    mel_db,
                    labels=dict(x="Time Frames", y="Mel Frequency Bands", color="dB"),
                    origin='lower',
                    color_continuous_scale="Viridis",
                    aspect="auto",
                    title="Log-Mel Spectrogram (dB)"
                )
                fig_mel.update_layout(height=280, margin=dict(l=20, r=20, t=35, b=20))
                st.plotly_chart(fig_mel, use_container_width=True)

            # Features and Prediction Card
            st.markdown("---")
            acol1, acol2 = st.columns([1, 1.2])

            with acol1:
                st.markdown("#### Audio Inference Results")
                pred = result["prediction"]
                conf = result["confidence"]
                st.metric(label="Predicted Audio Class", value=pred)
                st.metric(label=f"Confidence ({result.get('confidence_label', 'Score')})", value=f"{conf * 100:.1f}%")

                st.markdown("##### Extracted Acoustic Summary")
                summary = pipe_data["feature_summary"]
                st.write(f"- **Spectral Centroid:** {summary.get('spectral_centroid_mean', 0.0):.1f} Hz")
                st.write(f"- **Spectral Bandwidth:** {summary.get('spectral_bandwidth_mean', 0.0):.1f} Hz")
                st.write(f"- **Spectral Rolloff:** {summary.get('spectral_rolloff_mean', 0.0):.1f} Hz")
                st.write(f"- **Zero Crossing Rate (ZCR):** {summary.get('zcr_mean', 0.0):.4f}")
                st.write(f"- **RMS Audio Energy:** {summary.get('rms_energy_mean', 0.0):.4f}")

            with acol2:
                fig = plot_probabilities(result["probabilities"], "Class Probability Distribution (Audio)")
                st.plotly_chart(fig, use_container_width=True)

        except Exception as e:
            st.error(f"❌ Error processing audio: {str(e)}")
    else:
        st.info("👆 Please select or upload an audio file to begin acoustic analysis.")


# ========================================================
# 4. MULTIMODAL FUSION
# ========================================================
elif nav_choice == "4. Multimodal Fusion":
    st.markdown('<div class="main-title">Multimodal Fusion Engine</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Weighted Bayesian cross-modal integration of vision and audio evidence.</div>', unsafe_allow_html=True)

    col_img, col_aud = st.columns(2)

    with col_img:
        st.markdown("### 🖼️ Vision Modality Status")
        if st.session_state.image_result is not None:
            ires = st.session_state.image_result
            st.success(f"**Loaded:** {ires['prediction']} ({int(ires['confidence'] * 100)}% conf)")
            st.caption(f"Mode: {ires.get('mode', 'DEMO MODE')}")
        else:
            st.warning("No image analyzed yet.")
            if st.button("Load Quick Rain Image"):
                sample_img_path = os.path.join(SAMPLE_IMG_DIR, "Rain_1.jpg")
                st.session_state.image_result = predict_image(sample_img_path, force_demo=force_demo)
                st.rerun()

    with col_aud:
        st.markdown("### 🎙️ Audio Modality Status")
        if st.session_state.audio_result is not None:
            ares = st.session_state.audio_result
            st.success(f"**Loaded:** {ares['prediction']} ({int(ares['confidence'] * 100)}% conf)")
            st.caption(f"Mode: {ares.get('mode', 'DEMO MODE')}")
        else:
            st.warning("No audio analyzed yet.")
            if st.button("Load Quick Rain Audio"):
                sample_aud_path = os.path.join(SAMPLE_AUD_DIR, "Rain_1.wav")
                st.session_state.audio_result = predict_audio(sample_aud_path, force_demo=force_demo)
                st.rerun()

    st.markdown("---")
    st.markdown("### ⚖️ Modality Fusion Weights")
    st.write("Tune the relative confidence weight assigned to vision vs audio sensor inputs:")

    w_col1, w_col2 = st.columns(2)
    w_image = w_col1.slider("Image Modality Weight", min_value=0.0, max_value=1.0, value=0.50, step=0.05)
    w_audio = w_col2.slider("Audio Modality Weight", min_value=0.0, max_value=1.0, value=0.50, step=0.05)

    if st.button("⚡ Execute Multimodal Fusion Engine", type="primary", use_container_width=True):
        fusion_out = fuse_multimodal(
            image_result=st.session_state.image_result,
            audio_result=st.session_state.audio_result,
            image_weight=w_image,
            audio_weight=w_audio
        )
        st.session_state.fusion_result = fusion_out

    if st.session_state.fusion_result is not None:
        fres = st.session_state.fusion_result
        st.markdown("---")
        st.markdown("### 📈 Fusion Synthesis Results")

        res_col1, res_col2 = st.columns([1, 1.2])

        with res_col1:
            st.markdown(f"#### Condition: **{fres['condition']}**")
            st.markdown(f"#### Combined Confidence: **{fres['confidence'] * 100:.1f}%**")

            status = fres["fusion_status"]
            if "Agreement" in status:
                st.markdown(f'<span class="status-agree">🤝 {status}</span>', unsafe_allow_html=True)
            elif "Disagreement" in status:
                st.markdown(f'<span class="status-disagree">⚠️ {status}</span>', unsafe_allow_html=True)
            else:
                st.markdown(f'<span class="status-single">ℹ️ {status}</span>', unsafe_allow_html=True)

            st.markdown("##### Detailed Modality Diagnostics:")
            st.write(f"- **Image Support:** {fres['image_prediction']}")
            st.write(f"- **Audio Support:** {fres['audio_prediction']}")
            st.write(f"- **Weights Applied:** Vision = {fres['weights_used']['image']:.2f}, Audio = {fres['weights_used']['audio']:.2f}")

            st.info(f"**Explanation:**\n\n{fres['explanation']}")

        with res_col2:
            fig = plot_probabilities(fres["unified_probabilities"], "Unified Weather Condition Posterior Distribution")
            st.plotly_chart(fig, use_container_width=True)


# ========================================================
# 5. FINAL ASSESSMENT
# ========================================================
elif nav_choice == "5. Final Assessment":
    st.markdown('<div class="main-title">Final Weather Assessment</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Consolidated multi-sensor decision support report.</div>', unsafe_allow_html=True)

    if st.session_state.fusion_result is None:
        # Run default fusion if either modality exists
        if st.session_state.image_result or st.session_state.audio_result:
            st.session_state.fusion_result = fuse_multimodal(
                image_result=st.session_state.image_result,
                audio_result=st.session_state.audio_result,
                image_weight=0.5,
                audio_weight=0.5
            )
        else:
            st.warning("⚠️ No modalities currently analyzed. You can run Image and Audio analysis first, or load a preset scenario below.")
            scen_col1, scen_col2, scen_col3 = st.columns(3)
            if scen_col1.button("Load Clear Scenario"):
                st.session_state.image_result = predict_image(os.path.join(SAMPLE_IMG_DIR, "Clear_1.jpg"), force_demo=force_demo)
                st.session_state.audio_result = predict_audio(os.path.join(SAMPLE_AUD_DIR, "Clear_Background_1.wav"), force_demo=force_demo)
                st.session_state.fusion_result = fuse_multimodal(st.session_state.image_result, st.session_state.audio_result)
                st.rerun()
            if scen_col2.button("Load Storm Agreement Scenario"):
                st.session_state.image_result = predict_image(os.path.join(SAMPLE_IMG_DIR, "Storm_1.jpg"), force_demo=force_demo)
                st.session_state.audio_result = predict_audio(os.path.join(SAMPLE_AUD_DIR, "Thunder_1.wav"), force_demo=force_demo)
                st.session_state.fusion_result = fuse_multimodal(st.session_state.image_result, st.session_state.audio_result)
                st.rerun()
            if scen_col3.button("Load Disagreement Scenario"):
                st.session_state.image_result = predict_image(os.path.join(SAMPLE_IMG_DIR, "Clear_1.jpg"), force_demo=force_demo)
                st.session_state.audio_result = predict_audio(os.path.join(SAMPLE_AUD_DIR, "Thunder_1.wav"), force_demo=force_demo)
                st.session_state.fusion_result = fuse_multimodal(st.session_state.image_result, st.session_state.audio_result)
                st.rerun()

    if st.session_state.fusion_result is not None:
        fres = st.session_state.fusion_result

        # Big Result Card matching the exact prompt structure
        st.markdown("""
        <div style="background: linear-gradient(135deg, #1E3A8A 0%, #3B82F6 100%); color: white; padding: 25px; border-radius: 12px; margin-bottom: 25px;">
            <h2 style="color: white; margin-top: 0;">FINAL WEATHER ASSESSMENT</h2>
            <div style="display: flex; gap: 40px; margin-top: 15px;">
                <div>
                    <span style="font-size: 1rem; opacity: 0.85;">CONDITION</span>
                    <h1 style="color: #FACC15; margin: 0; font-size: 2.5rem;">""" + fres["condition"] + """</h1>
                </div>
                <div>
                    <span style="font-size: 1rem; opacity: 0.85;">CONFIDENCE</span>
                    <h1 style="color: #FFFFFF; margin: 0; font-size: 2.5rem;">""" + f"{fres['confidence'] * 100:.0f}%" + """</h1>
                </div>
                <div>
                    <span style="font-size: 1rem; opacity: 0.85;">FUSION STATUS</span>
                    <h2 style="color: #E0E7FF; margin: 0; font-size: 1.8rem;">""" + fres["fusion_status"] + """</h2>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("### 📋 Breakdown Report")
        rep_col1, rep_col2 = st.columns(2)
        with rep_col1:
            st.markdown(f"**Image Prediction:** {fres['image_prediction']}")
            st.markdown(f"**Audio Prediction:** {fres['audio_prediction']}")
            st.markdown(f"**Fusion Status:** `{fres['fusion_status']}`")
        with rep_col2:
            st.markdown(f"**Image Weight:** {fres['weights_used']['image'] * 100:.0f}%")
            st.markdown(f"**Audio Weight:** {fres['weights_used']['audio'] * 100:.0f}%")

        st.markdown("### 💡 Formal Explanation")
        st.success(fres["explanation"])

        # Academic Disclaimer
        st.caption("🛡️ **Disclaimer:** SheSoars is an academic prototype demonstration. It is not aviation-certified and does not replace operational meteorological radar or official airport METAR feeds.")

        # Download Report
        report_text = f"""==================================================
SHESOARS MULTIMODAL WEATHER ASSESSMENT REPORT
==================================================
Final Condition:     {fres['condition']}
Confidence:          {fres['confidence'] * 100:.1f}%
Fusion Status:       {fres['fusion_status']}

Image Support:       {fres['image_prediction']}
Audio Support:       {fres['audio_prediction']}

Weights:             Vision: {fres['weights_used']['image']}, Audio: {fres['weights_used']['audio']}

Explanation:
{fres['explanation']}
=================================================="""
        st.download_button(
            "📥 Download Formal Assessment Report (.txt)",
            report_text,
            file_name=f"SheSoars_Assessment_{fres['condition']}.txt",
            mime="text/plain"
        )


# ========================================================
# 6. ABOUT
# ========================================================
elif nav_choice == "6. About":
    st.markdown('<div class="main-title">About SheSoars</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Multimodal Weather Analysis Using Computer Vision and Audio Processing</div>', unsafe_allow_html=True)

    st.markdown("""
    ### 🎯 Project Overview
    **SheSoars** explores how asynchronous multi-sensor signals (visual imagery and acoustic recordings) can be jointly analyzed to enhance weather observation robustness. In conditions where optical cameras suffer from occlusion, fog, or glare, acoustic microphones can capture rain patter or thunder. Conversely, in loud noisy environments, visual cameras retain situational awareness.

    ### 🛠️ Architecture & Technologies
    - **Vision Pipeline:** OpenCV (bilateral filtering, CLAHE contrast enhancement, directional morphological streak gradient) + PyTorch MobileNetV2 CNN.
    - **Audio Pipeline:** Librosa (spectral noise gating, peak normalization, 13 MFCCs, 128 Mel Spectrogram bands, spectral centroid, bandwidth, rolloff, flatness, ZCR, RMS energy) + Scikit-Learn normalized classifier.
    - **Multimodal Fusion Engine:** Weighted confidence Bayesian-inspired projection into a unified condition space.
    - **Interactive Dashboard:** Streamlit + Plotly interactive charts.

    ### 🧪 Demo Mode vs Trained Model Mode
    - **Trained Model Mode:** Utilizes the fine-tuned MobileNetV2 image CNN and Librosa feature classifier trained on synthetic weather physics data.
    - **Demo Mode:** Deterministic rule-based fallback based on extracted physical features (sky saturation, cloud darkness, rain streaks, acoustic centroid, ZCR). Confidence is labeled as an uncalibrated prototype score.

    ### ⚖️ Academic Disclaimer & Ethical Compliance
    This project is an academic proof-of-concept. It does not claim aviation certification, does not replace Doppler radar or automated surface observing systems (ASOS/AWOS), and all confidence metrics are clearly attributed.
    """)
