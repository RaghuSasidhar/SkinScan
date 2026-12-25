# SkinScan | Classical ML Skin-Lesion Classification Prototype

SkinScan is an educational computer-vision project exploring binary benign/malignant image classification with hand-engineered features and a distance-weighted K-nearest-neighbors model. It is not a medical device or diagnostic service.

## Pipeline

1. Resize each input to 128×128 RGB.
2. Extract HOG shape/texture features, HSV histograms, LBP texture features and a simple asymmetry score.
3. Standardize features using `StandardScaler` fitted on the training split.
4. Fit a distance-weighted Euclidean KNN classifier (the training script uses `k=5`).
5. Evaluate on the separate test split via accuracy and per-class classification report; serialize classifier, scaler and neighbor metadata with joblib.
6. Streamlit loads the saved artifacts, displays a risk label and nearest training examples. The inference code uses a malignant threshold of 0.20; the default evaluation routine does not measure that custom threshold separately.

## Stack

Python, NumPy, OpenCV, Pillow, scikit-image, scikit-learn, joblib and Streamlit.

## Run locally

```sh
git clone https://github.com/RaghuSasidhar/SkinScan.git
cd SkinScan
python -m venv .venv
# Activate the virtual environment, then:
pip install -r requirements.txt
```

Provide your own properly licensed dataset in the directory layout expected by `knn_model.py`:

```text
archive (3)/melanoma_cancer_dataset/
  train/benign/   train/malignant/
  test/benign/    test/malignant/
```

```sh
python train_and_save.py
streamlit run app.py
```

The repository contains model/training/inference code, not the dataset or serialized model artifacts. The UI contains a hard-coded test-accuracy label; reproduce the training and test run before reporting any score. For meaningful evaluation, compare sensitivity, specificity, precision/recall and confusion matrices at the default and custom thresholds on appropriate held-out data. No clinical validation has been established.
