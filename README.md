# Facial Recognition System (PCA + SVM)

A supervised machine learning facial recognition pipeline built with Python, OpenCV, and Scikit-Learn. It downloads the Olivetti Faces dataset, preprocesses grayscale images, extracts facial features using Principal Component Analysis (Eigenfaces), and classifies individuals with a linear Support Vector Machine (SVM).

## How It Works
1. **Dataset Download (`download.py`):** Fetches the Olivetti Faces dataset and saves 200 labeled grayscale images (20 subjects × 10 images each) into a `dataset/` directory.
2. **Image Preprocessing:** Resizes images to `64×64`, applies histogram equalization to normalize lighting conditions, scales pixel values to `[0, 1]`, and flattens them into 1D feature vectors.
3. **Feature Extraction & Training:** Uses a Scikit-Learn pipeline combining **PCA** (50 whitened eigenface components) and a linear **SVC** (`C=1.0`) trained on a stratified 80/20 train-test split.
4. **Evaluation & Visualization:** Prints accuracy and a per-subject classification report, tests single-image recognition, and generates `results.png` showing sample predictions alongside a confusion matrix.

## Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd Facial-Recognition-PCA-SVM
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. 3. **Download the dataset and run the model:**
   ```bash
   python download_dataset.py
   python face_recognition.py
   ```
