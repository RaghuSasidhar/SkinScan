"""
knn_model.py  --  Feature extraction + KNN model for SkinScan
Features used:
  - HOG  (shape & texture via Histogram of Oriented Gradients)
  - HSV Color Histogram  (skin-tone aware colour distribution)
  - LBP  (Local Binary Pattern - captures micro-texture differences)
  - Symmetry & irregularity features (asymmetry score)
"""

import os
import numpy as np
from PIL import Image
import cv2
from skimage.feature import hog, local_binary_pattern
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
import joblib

# -- Constants -----------------------------------------------------------------
IMG_SIZE     = (128, 128)
HOG_PIXELS   = 8            # smaller cells capture finer texture detail
HOG_CELLS    = 2
HOG_ORIENT   = 9
COLOR_BINS   = 32
LBP_RADIUS   = 2
LBP_POINTS   = 16          # 8 * LBP_RADIUS
LBP_BINS     = LBP_POINTS + 2

DATASET_ROOT = os.path.join(os.path.dirname(__file__),
                            "archive (3)", "melanoma_cancer_dataset")

LABEL_MAP = {
    "benign":    0,
    "malignant": 1,
}
INV_LABEL = {v: k for k, v in LABEL_MAP.items()}

# Malignant probability threshold -- lower than 0.5 for clinical sensitivity.
# 0.20 means even 1-2 malignant neighbours out of 7 triggers a warning.
MALIGNANT_THRESHOLD = 0.20


# -- Feature extraction --------------------------------------------------------

def _asymmetry_score(gray: np.ndarray) -> float:
    """
    Simple asymmetry measure: compare left-right and top-bottom halves.
    Malignant lesions tend to be more asymmetric.
    """
    h, w = gray.shape
    lhs = gray[:, :w // 2]
    rhs = np.fliplr(gray[:, w // 2 : w // 2 * 2])
    tb  = gray[:h // 2, :]
    btm = np.flipud(gray[h // 2 : h // 2 * 2, :])
    lr_score = float(np.mean(np.abs(lhs.astype(np.float32) - rhs.astype(np.float32))))
    tb_score = float(np.mean(np.abs(tb.astype(np.float32)  - btm.astype(np.float32))))
    return lr_score + tb_score


def extract_features(pil_img: Image.Image) -> np.ndarray:
    """
    Return a 1-D numpy feature vector combining:
      - HOG   (shape / texture descriptor)
      - HSV colour histogram  (colour distribution)
      - LBP   (Local Binary Pattern -- micro-texture)
      - Asymmetry score (a key ABCD criterion for melanoma)
    """
    img_rgb = pil_img.convert("RGB").resize(IMG_SIZE)
    arr_rgb = np.array(img_rgb)
    gray    = cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2GRAY)

    # -- HOG features ----------------------------------------------------------
    hog_feats = hog(
        arr_rgb,
        orientations=HOG_ORIENT,
        pixels_per_cell=(HOG_PIXELS, HOG_PIXELS),
        cells_per_block=(HOG_CELLS, HOG_CELLS),
        channel_axis=-1,
        feature_vector=True,
    )

    # -- HSV colour histogram --------------------------------------------------
    arr_bgr = cv2.cvtColor(arr_rgb, cv2.COLOR_RGB2BGR)
    arr_hsv = cv2.cvtColor(arr_bgr, cv2.COLOR_BGR2HSV)
    color_feats = []
    for ch in range(3):
        hist, _ = np.histogram(arr_hsv[:, :, ch], bins=COLOR_BINS,
                               range=(0, 256), density=True)
        color_feats.extend(hist)
    color_feats = np.array(color_feats)

    # -- LBP texture -----------------------------------------------------------
    lbp      = local_binary_pattern(gray, LBP_POINTS, LBP_RADIUS, method="uniform")
    lbp_hist, _ = np.histogram(lbp.ravel(), bins=LBP_BINS,
                               range=(0, LBP_BINS), density=True)

    # -- Asymmetry score -------------------------------------------------------
    asym = np.array([_asymmetry_score(gray)])

    return np.concatenate([hog_feats, color_feats, lbp_hist, asym])


def extract_features_from_path(img_path: str) -> np.ndarray:
    return extract_features(Image.open(img_path))


# -- Model building ------------------------------------------------------------

def _load_split(split: str):
    """Load all images from train or test split. Returns (X, y, paths)."""
    X, y, paths = [], [], []
    split_dir = os.path.join(DATASET_ROOT, split)
    for label_name, label_idx in LABEL_MAP.items():
        label_dir = os.path.join(split_dir, label_name)
        if not os.path.isdir(label_dir):
            continue
        for fname in os.listdir(label_dir):
            if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            fpath = os.path.join(label_dir, fname)
            try:
                feats = extract_features_from_path(fpath)
                X.append(feats)
                y.append(label_idx)
                paths.append(fpath)
            except Exception:
                pass
    return np.array(X), np.array(y), paths


def build_knn(k: int = 7):
    """
    Extract features from all training images, fit StandardScaler + KNN.
    Uses k=7 for more stable voting.
    Returns: (knn, scaler, train_paths, train_labels)
    """
    print("[INFO] Loading training images ...")
    X_train, y_train, paths = _load_split("train")
    print(f"[INFO] Loaded {len(X_train)} training images.")

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)

    knn = KNeighborsClassifier(
        n_neighbors=k,
        metric="euclidean",
        weights="distance",   # closer neighbours vote more strongly
        algorithm="ball_tree",
        n_jobs=-1,
    )
    knn.fit(X_scaled, y_train)
    print("[INFO] KNN trained successfully.")
    return knn, scaler, paths, y_train


# -- Inference -----------------------------------------------------------------

def predict(pil_img: Image.Image, knn: KNeighborsClassifier,
            scaler: StandardScaler, train_paths: list, train_labels: np.ndarray):
    """
    Predict risk for a PIL image.

    Uses lowered malignant threshold (0.35) and distance-weighted voting
    for better clinical sensitivity.
    """
    feats  = extract_features(pil_img).reshape(1, -1)
    scaled = scaler.transform(feats)

    proba   = knn.predict_proba(scaled)[0]   # [P(benign), P(malignant)]
    p_malig = float(proba[1])

    # Apply lowered threshold for malignant
    if p_malig >= MALIGNANT_THRESHOLD:
        pred_idx   = 1
        confidence = p_malig
    else:
        pred_idx   = 0
        confidence = float(proba[0])

    label_name = INV_LABEL[pred_idx]

    # Nearest neighbours for display
    distances, indices = knn.kneighbors(scaled)
    neighbour_info = [
        (train_paths[i], INV_LABEL[int(train_labels[i])])
        for i in indices[0]
    ]

    # Risk level driven by P(malignant)
    if p_malig < MALIGNANT_THRESHOLD:
        risk = "LOW"
    elif p_malig < 0.55:
        risk = "MODERATE"
    else:
        risk = "HIGH"

    return {
        "label":      label_name,
        "label_idx":  pred_idx,
        "confidence": confidence,
        "risk_level": risk,
        "neighbours": neighbour_info,
        "proba":      proba,
        "p_malig":    p_malig,
    }
