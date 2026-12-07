# SheSoars: Multimodal Weather Analysis Using Computer Vision and Audio Processing

An academic prototype and decision-support system that processes environmental images and audio recordings independently, then synthesizes their predictions using an explainable multimodal fusion engine.

---

## 📌 Project Overview
Traditional automated weather observation often relies on single-modality sensors (e.g., optical cameras or radar). In adverse real-world conditions, optical cameras can be blinded by fog, glare, or darkness, while audio microphones can be corrupted by ambient noise. **SheSoars** demonstrates **multimodal sensor fusion**:
1. **Weather Image Analysis:** Uses OpenCV for noise reduction, CLAHE contrast enhancement, directional morphological precipitation streak detection, and a fine-tuned MobileNetV2 CNN classifier.
2. **Environmental Audio Analysis:** Uses Librosa for noise filtering, peak normalization, MFCCs, 128-band Mel Spectrograms, and spectral characteristics (centroid, bandwidth, rolloff, flatness, ZCR, RMS energy), paired with a feature classifier.
3. **Multimodal Fusion Engine:** Weighted confidence integration projecting modality outputs onto a unified weather space, detecting agreement or disagreement, and providing human-readable explanations.

---

## 🏗️ Architecture & System Workflow

```
INPUT 1: WEATHER IMAGE                           INPUT 2: ENVIRONMENTAL AUDIO
        ↓                                                    ↓
Image Preprocessing (OpenCV)                         Noise Filtering (STFT Gating)
        ↓                                                    ↓
Image Enhancement (CLAHE + Sharpening)               Signal Normalization
        ↓                                                    ↓
Precipitation Region Detection                       Feature Extraction (Librosa)
(Directional Morphological Gradients)                (MFCC + Mel Spec + Spectral + ZCR)
        ↓                                                    ↓
MobileNetV2 Vision Model                             Acoustic Feature Classifier
(or Deterministic Demo Fallback)                     (or Deterministic Demo Fallback)
        ↓                                                    ↓
Image Prediction + Confidence                        Audio Prediction + Confidence
        └─────────────────────────┬──────────────────────────┘
                                  ▼
                     MULTIMODAL FUSION ENGINE
                     P_final(c) = w_img * P_img(c) + w_aud * P_aud(c)
                                  ↓
                       FINAL WEATHER ASSESSMENT
                       • Unified Weather Condition
                       • Combined Confidence Score
                       • Modality Agreement / Disagreement
                       • Transparent Physical Explanation
                                  ↓
                        STREAMLIT DASHBOARD
```

---

## 🧰 Technologies
- **Language:** Python 3.10+
- **User Interface:** Streamlit, Plotly, Matplotlib
- **Computer Vision:** OpenCV, PIL, PyTorch, Torchvision (MobileNetV2)
- **Audio Processing:** Librosa, SoundFile, SciPy, Scikit-learn
- **Data Engineering:** NumPy, Pandas, OpenPyXL

---

## 📁 Project Structure

```
SheSoars/
│
├── app.py                            # Interactive Streamlit Web Application
├── requirements.txt                  # Python dependencies
├── README.md                         # Documentation & academic reference
├── train_and_generate_dataset.py     # Multimodal dataset generator & model trainer
│
├── models/
│   ├── __init__.py
│   ├── image_model.py                # MobileNetV2 architecture & vision inference
│   ├── audio_model.py                # Librosa feature classifier & acoustic inference
│   ├── fusion.py                     # Multimodal fusion algorithm & agreement logic
│   ├── mobilenet_weather.pth         # Trained MobileNetV2 weights checkpoint
│   └── audio_classifier.pkl          # Trained acoustic classifier artifact
│
├── image_processing/
│   ├── __init__.py                   # process_image pipeline
│   ├── preprocessing.py              # OpenCV loading, resizing, denoising
│   ├── enhancement.py                # CLAHE, unsharp mask, gamma adjustment
│   └── precipitation_detection.py    # Directional streak & droplet detection
│
├── audio_processing/
│   ├── __init__.py                   # process_audio pipeline
│   ├── preprocessing.py              # Librosa loading, noise filtering, normalization
│   └── feature_extraction.py         # MFCC, Mel spec, spectral centroid, ZCR, RMS
│
├── utils/
│   └── confidence.py                 # Softmax probability & demo score explanations
│
├── sample_data/
│   ├── images/                       # Sample images for instant test in UI
│   ├── audio/                        # Sample audio WAV files for instant test in UI
│   ├── SheSoars_multimodal_weather_dataset.csv   # Exported dataset table
│   └── SheSoars_multimodal_weather_dataset.xlsx  # Multi-sheet Excel dataset
│
├── outputs/                          # Storage for reports and generated plots
└── tests/
    ├── test_image_processing.py      # Unit tests for image pipeline
    ├── test_audio_processing.py      # Unit tests for audio pipeline
    └── test_fusion.py                # Unit tests for multimodal fusion engine
```

---

## ⚙️ Installation & Setup

1. **Clone or Navigate to the Repository:**
   ```bash
   cd c:\shesoars
   ```

2. **Install Required Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **(Optional) Re-generate Dataset and Retrain Models:**
   ```bash
   python train_and_generate_dataset.py
   ```
   *This automatically synthesizes multimodal samples, trains MobileNetV2 and the Librosa classifier, and creates the CSV and Excel dataset files.*

---

## 🚀 Running the Streamlit Dashboard

Run the following command in your terminal:
```bash
streamlit run app.py
```
Streamlit will launch locally, typically at:
👉 **`http://localhost:8501`**

---

## 🧪 Running Unit Tests

Run the full automated test suite:
```bash
python -m unittest discover tests
```
All 15 tests cover image preprocessing, precipitation streak detection, audio feature extraction, audio normalization, fusion mathematics, agreement/disagreement logic, and single-modality fallbacks.

---

## 🔬 Demo Mode vs Trained Model Mode

- **TRAINED MODEL MODE:**
  - Active when model artifacts (`mobilenet_weather.pth` and `audio_classifier.pkl`) are detected on disk.
  - Generates calibrated posterior probabilities using softmax activations.
- **DEMO MODE:**
  - Can be forced using the toggle in the Streamlit sidebar or activates automatically if weights are absent.
  - Executes transparent, deterministic physical heuristics (HSV sky color distribution, dark cloud ratio, Sobel streak counts, acoustic spectral centroid, and zero crossing rates).
  - Explicitly labeled as a **Prototype confidence score** to maintain scientific integrity.

---

## 🔌 How to Plug in Custom Models

### 1. Custom Image CNN (e.g. ResNet, EfficientNet, YOLO)
1. Open `models/image_model.py`.
2. Replace or update `build_mobilenet_model()` or the inference block in `predict_image()`.
3. Save your PyTorch checkpoint to `models/mobilenet_weather.pth` with state dict matching `IMAGE_CLASSES = ["Clear", "Cloudy", "Rain", "Storm"]`.

### 2. Custom Audio Deep Learning Model (e.g. AST, CNN-14, Wav2Vec2)
1. Open `models/audio_model.py`.
2. Load your custom model inside `get_audio_model()`.
3. In `predict_audio()`, pass either the raw audio waveform or the extracted Mel spectrogram to your model and return softmax probabilities over `AUDIO_CLASSES = ["Rain", "Thunder", "Wind", "Clear/Background"]`.

---

## 📊 Dataset Export
The generated dataset is exported in two accessible formats inside `sample_data/`:
1. **`SheSoars_multimodal_weather_dataset.csv`**: Multimodal synchronized pairs containing visual attributes and acoustic descriptors.
2. **`SheSoars_multimodal_weather_dataset.xlsx`**: Excel workbook with three distinct sheets: `Multimodal_Pairs`, `Image_Dataset`, and `Audio_Dataset`.
Both files can be downloaded directly from the Streamlit sidebar.

---

## 🔮 Future Improvements
1. Integration of real-time weather camera feeds (RTSP/IP cams).
2. Deep learning radar reflectivity fusion with Dual-Pol radar data.
3. Attention-based cross-modal Transformer fusion (e.g., Cross-Attention Multi-Modal Transformers).
4. Edge deployment on NVIDIA Jetson or Raspberry Pi with MEMS microphone arrays.

---

## ⚖️ Academic Notice & Disclaimer
*SheSoars is an academic prototype designed for collegiate review, research experimentation, and decision-support demonstration. It is not aviation-certified and must not be used as a primary system for aircraft dispatch, navigation, or flight clearance.*
