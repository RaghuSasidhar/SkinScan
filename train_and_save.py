"""
train_and_save.py  —  One-time script to train KNN and save model artifacts.
Run once before launching the Streamlit app:
    python train_and_save.py
"""

import os
import time
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from knn_model import build_knn, _load_split, DATASET_ROOT

MODEL_PATH  = os.path.join(os.path.dirname(__file__), "knn_model.pkl")
SCALER_PATH = os.path.join(os.path.dirname(__file__), "knn_scaler.pkl")
PATHS_PATH  = os.path.join(os.path.dirname(__file__), "knn_paths.pkl")
LABELS_PATH = os.path.join(os.path.dirname(__file__), "knn_labels.pkl")

def main():
    start = time.time()

    # ── Train ──────────────────────────────────────────────────────────────────
    knn, scaler, train_paths, train_labels = build_knn(k=5)

    # ── Evaluate on test split ─────────────────────────────────────────────────
    print("\n[INFO] Evaluating on test split ...")
    X_test, y_test, _ = _load_split("test")
    if len(X_test) > 0:
        X_test_scaled = scaler.transform(X_test)
        y_pred = knn.predict(X_test_scaled)
        acc = accuracy_score(y_test, y_pred)
        print(f"\n[RESULT] Test Accuracy: {acc * 100:.2f}%\n")
        print(classification_report(y_test, y_pred,
                                    target_names=["benign", "malignant"]))
    else:
        print("[WARN] No test images found - skipping evaluation.")

    # ── Save ───────────────────────────────────────────────────────────────────
    joblib.dump(knn,          MODEL_PATH)
    joblib.dump(scaler,       SCALER_PATH)
    joblib.dump(train_paths,  PATHS_PATH)
    joblib.dump(train_labels, LABELS_PATH)

    elapsed = time.time() - start
    print(f"\n[OK] Model saved to {MODEL_PATH}")
    print(f"[OK] Scaler saved  to {SCALER_PATH}")
    print(f"[INFO] Total time: {elapsed:.1f}s")

if __name__ == "__main__":
    main()
