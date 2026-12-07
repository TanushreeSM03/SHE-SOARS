"""
SheSoars - Dataset Generation and Training Pipeline
1. Synthesizes a structured multimodal dataset of weather images and audio.
2. Trains MobileNetV2 (PyTorch) on the generated image dataset.
3. Extracts Librosa features and trains an audio classifier (scikit-learn MLP).
4. Exports the entire training dataset to CSV and Excel (.xlsx) files.
5. Populates sample_data/ for immediate interactive testing in the Streamlit UI.
"""

import os
import random
import numpy as np
import pandas as pd
import cv2
import soundfile as sf
import librosa
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import pickle

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image

# Ensure seed reproducibility
np.random.seed(42)
random.seed(42)
torch.manual_seed(42)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset_storage")
IMAGES_DIR = os.path.join(DATASET_DIR, "images")
AUDIO_DIR = os.path.join(DATASET_DIR, "audio")
SAMPLE_IMG_DIR = os.path.join(BASE_DIR, "sample_data", "images")
SAMPLE_AUD_DIR = os.path.join(BASE_DIR, "sample_data", "audio")

os.makedirs(IMAGES_DIR, exist_ok=True)
os.makedirs(AUDIO_DIR, exist_ok=True)
os.makedirs(SAMPLE_IMG_DIR, exist_ok=True)
os.makedirs(SAMPLE_AUD_DIR, exist_ok=True)

IMAGE_CLASSES = ["Clear", "Cloudy", "Rain", "Storm"]
AUDIO_CLASSES = ["Rain", "Thunder", "Wind", "Clear/Background"]


# ==========================================
# 1. IMAGE SYNTHESIS ENGINE
# ==========================================
def generate_synthetic_weather_image(cls_name: str, width: int = 224, height: int = 224) -> np.ndarray:
    """
    Generate synthetic weather images with realistic visual physics:
    - Clear: Deep blue gradient sky with solar halo.
    - Cloudy: Diffuse overcast sky with turbulent fractal-like clouds.
    - Rain: Gray overcast sky overlaid with directional raindrops/streaks.
    - Storm: Dark charcoal/indigo turbulent sky with high contrast lightning burst.
    """
    img = np.zeros((height, width, 3), dtype=np.uint8)

    if cls_name == "Clear":
        # Sky blue gradient (BGR format)
        for y in range(height):
            ratio = y / height
            # From sky blue at top to bright horizon
            b = int(220 - 50 * ratio + random.randint(-4, 4))
            g = int(160 - 30 * ratio + random.randint(-4, 4))
            r = int(70 + 40 * ratio + random.randint(-4, 4))
            img[y, :] = [np.clip(b, 0, 255), np.clip(g, 0, 255), np.clip(r, 0, 255)]

        # Solar glow
        sun_x = random.randint(int(width * 0.6), int(width * 0.85))
        sun_y = random.randint(int(height * 0.15), int(height * 0.35))
        cv2.circle(img, (sun_x, sun_y), 32, (180, 240, 255), -1)
        img = cv2.GaussianBlur(img, (9, 9), 0)

    elif cls_name == "Cloudy":
        # Overcast soft gray clouds
        base_gray = random.randint(140, 190)
        img[:] = [base_gray, base_gray, base_gray]
        noise = np.random.normal(0, 25, (height, width, 3)).astype(np.float32)
        blurred_noise = cv2.GaussianBlur(noise, (31, 31), 0)
        img = np.clip(img.astype(np.float32) + blurred_noise, 0, 255).astype(np.uint8)

    elif cls_name == "Rain":
        # Gray-blue cloudy base
        base_b = random.randint(110, 140)
        base_g = random.randint(100, 130)
        base_r = random.randint(90, 120)
        img[:] = [base_b, base_g, base_r]
        noise = np.random.normal(0, 18, (height, width, 3)).astype(np.float32)
        blurred_noise = cv2.GaussianBlur(noise, (21, 21), 0)
        img = np.clip(img.astype(np.float32) + blurred_noise, 0, 255).astype(np.uint8)

        # Draw rain streaks
        num_streaks = random.randint(90, 220)
        angle_dx = random.randint(2, 6)
        streak_len = random.randint(10, 24)
        for _ in range(num_streaks):
            x1 = random.randint(0, width - 1)
            y1 = random.randint(0, height - streak_len - 1)
            x2 = min(width - 1, x1 + angle_dx)
            y2 = y1 + streak_len
            color = random.randint(190, 245)
            cv2.line(img, (x1, y1), (x2, y2), (color, color, color), 1)

    elif cls_name == "Storm":
        # Dark violent charcoal/indigo sky
        base_b = random.randint(45, 75)
        base_g = random.randint(35, 60)
        base_r = random.randint(30, 55)
        img[:] = [base_b, base_g, base_r]
        noise = np.random.normal(0, 30, (height, width, 3)).astype(np.float32)
        blurred_noise = cv2.GaussianBlur(noise, (41, 41), 0)
        img = np.clip(img.astype(np.float32) + blurred_noise, 0, 255).astype(np.uint8)

        # Add heavy rain streaks
        num_streaks = random.randint(120, 280)
        for _ in range(num_streaks):
            x1 = random.randint(0, width - 1)
            y1 = random.randint(0, height - 20)
            cv2.line(img, (x1, y1), (x1 + 4, y1 + 18), (170, 180, 210), 1)

        # 50% chance of high-contrast lightning branch
        if random.random() > 0.4:
            lx = random.randint(int(width * 0.3), int(width * 0.7))
            curr_y = 0
            curr_x = lx
            while curr_y < int(height * 0.75):
                next_y = curr_y + random.randint(10, 25)
                next_x = curr_x + random.randint(-15, 15)
                cv2.line(img, (curr_x, curr_y), (next_x, next_y), (255, 255, 230), 2)
                curr_x, curr_y = next_x, next_y

    return img


# ==========================================
# 2. AUDIO SYNTHESIS ENGINE
# ==========================================
def generate_synthetic_weather_audio(cls_name: str, duration: float = 3.0, sr: int = 22050) -> np.ndarray:
    """
    Generate synthetic environmental audio with realistic acoustic physics:
    - Clear/Background: Low level pink noise, quiet ambient background, subtle melodic tone (bird chirp).
    - Wind: Modulated low-frequency noise gusts (100 Hz - 700 Hz).
    - Rain: Dense stochastic raindrops, high ZCR, mid-high frequency hiss.
    - Thunder: Deep low frequency resonant explosive rumble with exponential decay.
    """
    num_samples = int(duration * sr)
    t = np.linspace(0, duration, num_samples, endpoint=False)

    if cls_name == "Clear/Background":
        # Ambient low-energy white/pink noise
        white = np.random.normal(0, 0.008, num_samples)
        # Subtle gentle bird chirp in background
        chirp = 0.015 * np.sin(2 * np.pi * (2200 + 400 * np.sin(2 * np.pi * 3 * t)) * t) * (t < 0.6)
        audio = white + chirp

    elif cls_name == "Wind":
        # Low frequency bandpass noise with slow gust modulation
        white = np.random.normal(0, 0.1, num_samples)
        # 0.5 Hz - 1.5 Hz gust envelope
        envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 0.8 * t)
        # Low-pass filter approximation using moving average
        kernel_size = 45
        kernel = np.ones(kernel_size) / kernel_size
        wind_low = np.convolve(white, kernel, mode="same")
        audio = wind_low * envelope * 2.5

    elif cls_name == "Rain":
        # High frequency rain patter
        white = np.random.normal(0, 0.08, num_samples)
        # High pass approximation: difference from moving average
        kernel_size = 15
        kernel = np.ones(kernel_size) / kernel_size
        smooth = np.convolve(white, kernel, mode="same")
        rain_drops = white - smooth
        # Add random drop impacts
        num_drops = int(duration * 120)
        drop_indices = np.random.randint(0, num_samples, num_drops)
        rain_drops[drop_indices] += np.random.uniform(0.1, 0.25, num_drops)
        audio = rain_drops * 1.2

    elif cls_name == "Thunder":
        # Low frequency rumble burst
        rumble_freq = 65 + 30 * np.sin(2 * np.pi * 4 * t)
        base_rumble = np.sin(2 * np.pi * rumble_freq * t)
        # Exponential attack and slow decay for thunder clap
        envelope = np.exp(-1.5 * np.maximum(0, t - 0.2)) * (t >= 0.1)
        noise = np.random.normal(0, 0.12, num_samples)
        # Rain background during storm
        audio = (base_rumble * envelope * 0.8) + (noise * 0.05) + (envelope * noise * 0.4)

    # Normalize to avoid clipping
    max_val = np.max(np.abs(audio))
    if max_val > 1e-5:
        audio = audio / max_val * 0.85
    return audio.astype(np.float32)


# ==========================================
# 3. BUILD DATASET & EXTRACT METRICS
# ==========================================
def build_dataset_and_metadata(samples_per_class: int = 40):
    """
    Builds the multimodal dataset across all classes, exports sample files,
    and returns DataFrames for images and audio.
    """
    print(f"[*] Generating {samples_per_class} multimodal samples per category...")
    img_records = []
    aud_records = []

    # 1. Images
    for cls in IMAGE_CLASSES:
        for i in range(samples_per_class):
            sample_id = f"img_{cls.lower()}_{i+1:03d}"
            img = generate_synthetic_weather_image(cls)
            file_name = f"{sample_id}.jpg"
            file_path = os.path.join(IMAGES_DIR, file_name)
            cv2.imwrite(file_path, img)

            # Copy first 3 of each category to sample_data/images for instant UI demo
            if i < 3:
                sample_target = os.path.join(SAMPLE_IMG_DIR, f"{cls}_{i+1}.jpg")
                cv2.imwrite(sample_target, img)

            # Extract basic statistical properties for dataset table
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
            mean_b, mean_g, mean_r = cv2.mean(img)[:3]
            mean_h, mean_s, mean_v = cv2.mean(hsv)[:3]

            img_records.append({
                "sample_id": sample_id,
                "modality": "Image",
                "weather_class": cls,
                "file_path": file_path,
                "mean_brightness": round(float(mean_v), 2),
                "mean_saturation": round(float(mean_s), 2),
                "mean_red": round(float(mean_r), 2),
                "mean_green": round(float(mean_g), 2),
                "mean_blue": round(float(mean_b), 2),
            })

    # 2. Audio
    sr = 22050
    for cls in AUDIO_CLASSES:
        safe_cls_name = cls.replace("/", "_")
        for i in range(samples_per_class):
            sample_id = f"aud_{safe_cls_name.lower()}_{i+1:03d}"
            y = generate_synthetic_weather_audio(cls, duration=3.0, sr=sr)
            file_name = f"{sample_id}.wav"
            file_path = os.path.join(AUDIO_DIR, file_name)
            sf.write(file_path, y, sr)

            # Copy first 3 to sample_data/audio for instant UI demo
            if i < 3:
                sample_target = os.path.join(SAMPLE_AUD_DIR, f"{safe_cls_name}_{i+1}.wav")
                sf.write(sample_target, y, sr)

            # Extract Librosa features
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=5)
            centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
            rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
            zcr = librosa.feature.zero_crossing_rate(y)
            rms = librosa.feature.rms(y=y)

            aud_records.append({
                "sample_id": sample_id,
                "modality": "Audio",
                "weather_class": cls,
                "file_path": file_path,
                "spectral_centroid_mean": round(float(np.mean(centroid)), 2),
                "spectral_rolloff_mean": round(float(np.mean(rolloff)), 2),
                "zcr_mean": round(float(np.mean(zcr)), 5),
                "rms_energy_mean": round(float(np.mean(rms)), 5),
                "mfcc_1": round(float(np.mean(mfcc[0])), 2),
                "mfcc_2": round(float(np.mean(mfcc[1])), 2),
                "mfcc_3": round(float(np.mean(mfcc[2])), 2),
            })

    df_img = pd.DataFrame(img_records)
    df_aud = pd.DataFrame(aud_records)

    # Combined master dataset export
    combined_rows = []
    # Interleave multimodal pairs
    n_pairs = min(len(df_img), len(df_aud))
    for idx in range(n_pairs):
        r_img = df_img.iloc[idx].to_dict()
        r_aud = df_aud.iloc[idx].to_dict()
        combined_rows.append({
            "pair_id": f"pair_{idx+1:03d}",
            "image_sample_id": r_img["sample_id"],
            "image_class": r_img["weather_class"],
            "image_brightness": r_img["mean_brightness"],
            "image_saturation": r_img["mean_saturation"],
            "audio_sample_id": r_aud["sample_id"],
            "audio_class": r_aud["weather_class"],
            "audio_spectral_centroid": r_aud["spectral_centroid_mean"],
            "audio_zcr": r_aud["zcr_mean"],
            "audio_rms_energy": r_aud["rms_energy_mean"],
        })
    df_master = pd.DataFrame(combined_rows)

    # Save to CSV and Excel
    csv_path = os.path.join(BASE_DIR, "sample_data", "SheSoars_multimodal_weather_dataset.csv")
    xlsx_path = os.path.join(BASE_DIR, "sample_data", "SheSoars_multimodal_weather_dataset.xlsx")

    df_master.to_csv(csv_path, index=False)
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df_master.to_excel(writer, sheet_name="Multimodal_Pairs", index=False)
        df_img.to_excel(writer, sheet_name="Image_Dataset", index=False)
        df_aud.to_excel(writer, sheet_name="Audio_Dataset", index=False)

    print(f"[+] Dataset saved to CSV: {csv_path}")
    print(f"[+] Dataset saved to Excel: {xlsx_path}")

    return df_img, df_aud


# ==========================================
# 4. TRAIN MOBILENETV2 (PYTORCH) ON IMAGES
# ==========================================
class WeatherDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform=None):
        self.df = df
        self.transform = transform
        self.class_to_idx = {c: i for i, c in enumerate(IMAGE_CLASSES)}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_bgr = cv2.imread(row["file_path"])
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        label = self.class_to_idx[row["weather_class"]]
        if self.transform:
            tensor = self.transform(pil_img)
        else:
            tensor = transforms.ToTensor()(pil_img)
        return tensor, label


def train_image_mobilenet(df_img: pd.DataFrame, epochs: int = 5):
    """
    Fine-tunes MobileNetV2 architecture on generated weather images.
    Saves weights to models/mobilenet_weather.pth.
    """
    print("\n[*] Training MobileNetV2 Vision Model...")
    train_df, val_df = train_test_split(df_img, test_size=0.2, random_state=42, stratify=df_img["weather_class"])

    img_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_ds = WeatherDataset(train_df, transform=img_transform)
    val_ds = WeatherDataset(val_df, transform=img_transform)

    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False)

    from models.image_model import build_mobilenet_model
    model = build_mobilenet_model(len(IMAGE_CLASSES))
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for tensors, labels in train_loader:
            tensors, labels = tensors.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(tensors)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(labels)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += len(labels)

        train_acc = correct / max(total, 1)
        print(f"    Epoch {epoch+1}/{epochs} | Loss: {total_loss/total:.4f} | Train Acc: {train_acc*100:.1f}%")

    model.eval()
    val_correct = 0
    val_total = 0
    with torch.no_grad():
        for tensors, labels in val_loader:
            tensors, labels = tensors.to(device), labels.to(device)
            outputs = model(tensors)
            _, preds = torch.max(outputs, 1)
            val_correct += (preds == labels).sum().item()
            val_total += len(labels)

    val_acc = val_correct / max(val_total, 1)
    print(f"[+] MobileNetV2 Validation Accuracy: {val_acc*100:.1f}%")

    # Save trained checkpoint
    save_path = os.path.join(BASE_DIR, "models", "mobilenet_weather.pth")
    torch.save({"model_state_dict": model.state_dict(), "val_accuracy": val_acc}, save_path)
    print(f"[+] Saved trained MobileNetV2 weights to: {save_path}")


# ==========================================
# 5. TRAIN AUDIO CLASSIFIER (LIBROSA + SKLEARN)
# ==========================================
def train_audio_model(df_aud: pd.DataFrame):
    """
    Trains a normalized classifier pipeline on extracted Librosa acoustic features.
    Saves trained pipeline to models/audio_classifier.pkl.
    """
    print("\n[*] Training Librosa Feature Audio Classifier with Scaler...")
    from audio_processing import process_audio
    from models.audio_model import extract_feature_vector
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import Pipeline

    X_list = []
    y_list = []

    for _, row in df_aud.iterrows():
        fpath = row["file_path"]
        processed = process_audio(fpath)
        vec = extract_feature_vector(processed)[0]
        X_list.append(vec)
        y_list.append(row["weather_class"])

    X = np.array(X_list)
    y = np.array(y_list)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    clf = Pipeline([
        ('scaler', StandardScaler()),
        ('rf', RandomForestClassifier(n_estimators=60, random_state=42))
    ])
    clf.fit(X_train, y_train)

    train_score = clf.score(X_train, y_train)
    test_score = clf.score(X_test, y_test)
    print(f"[+] Audio Classifier Train Acc: {train_score*100:.1f}% | Test Acc: {test_score*100:.1f}%")

    audio_save_path = os.path.join(BASE_DIR, "models", "audio_classifier.pkl")
    with open(audio_save_path, "wb") as f:
        pickle.dump(clf, f)
    print(f"[+] Saved audio classifier to: {audio_save_path}")


if __name__ == "__main__":
    df_img, df_aud = build_dataset_and_metadata(samples_per_class=40)
    train_image_mobilenet(df_img, epochs=5)
    train_audio_model(df_aud)
    print("\n[SUCCESS] Dataset generated and both models successfully trained!")
