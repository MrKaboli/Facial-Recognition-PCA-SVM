import os
import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay,
)

FOLDER_PATH = "dataset"
IMG_SIZE = 64            # every image is resized to IMG_SIZE x IMG_SIZE
N_COMPONENTS = 50        # number of PCA components (eigenfaces)
VALID_EXTENSIONS = (".png", ".jpg", ".jpeg")


# ---------------------------------------------------------------------------
# PREPROCESSING
# ---------------------------------------------------------------------------
def preprocess_image(gray_image):
    """
    Preprocess one grayscale image:
      1. Resize to a fixed size
      2. Histogram equalization (reduces lighting differences)
      3. Normalize pixel values to 0-1
      4. Flatten to a 1D feature vector
    """
    resized = cv2.resize(gray_image, (IMG_SIZE, IMG_SIZE))
    equalized = cv2.equalizeHist(resized)
    normalized = equalized.astype(np.float32) / 255.0
    return normalized.flatten()


def load_dataset(folder_path):
    """Read every image in the folder and return features X and labels y."""
    X_data, y_labels = [], []
    skipped = 0

    for filename in sorted(os.listdir(folder_path)):
        if not filename.lower().endswith(VALID_EXTENSIONS):
            continue

        # "Subject3_7.png" -> label "Subject3"
        label = filename.split("_")[0]

        img_path = os.path.join(folder_path, filename)
        gray_image = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        if gray_image is None:   # unreadable / corrupted file
            print(f"Warning: could not read {filename}, skipping.")
            skipped += 1
            continue

        X_data.append(preprocess_image(gray_image))
        y_labels.append(label)

    return np.array(X_data), np.array(y_labels), skipped


# ---------------------------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------------------------
print(f"Loading images from the '{FOLDER_PATH}' folder...")

if not os.path.isdir(FOLDER_PATH):
    sys.exit(f"Folder '{FOLDER_PATH}' not found. Run download_dataset.py first.")

X, y, skipped = load_dataset(FOLDER_PATH)

if len(X) == 0:
    sys.exit("No images were loaded. Check the dataset folder.")

print(f"Loaded and preprocessed {len(X)} images "
      f"({len(np.unique(y))} people, {skipped} skipped).")

# ---------------------------------------------------------------------------
# SPLIT (stratified so every person appears in both train and test sets)
# ---------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Training images: {len(X_train)} | Testing images: {len(X_test)}")

# ---------------------------------------------------------------------------
# TRAIN: PCA (feature extraction) + SVM (supervised classifier)
# ---------------------------------------------------------------------------
print("Training the supervised learning model (PCA + SVM)...")

model = make_pipeline(
    PCA(n_components=N_COMPONENTS, whiten=True, random_state=42),
    SVC(kernel="linear", C=1.0),
)
model.fit(X_train, y_train)

# ---------------------------------------------------------------------------
# EVALUATE
# ---------------------------------------------------------------------------
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print(f"\nFacial Recognition System Accuracy: {accuracy * 100:.2f}%\n")
print("Classification report (precision / recall per person):")
print(classification_report(y_test, predictions, zero_division=0))


# ---------------------------------------------------------------------------
# RECOGNIZE A SINGLE IMAGE
# ---------------------------------------------------------------------------
def recognize_face(image_path):
    """Load one image file and return the predicted person."""
    gray_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if gray_image is None:
        raise ValueError(f"Could not read image: {image_path}")
    features = preprocess_image(gray_image).reshape(1, -1)
    return model.predict(features)[0]


# Demo: recognize one image from the dataset
sample_file = sorted(
    f for f in os.listdir(FOLDER_PATH) if f.lower().endswith(VALID_EXTENSIONS)
)[0]
sample_path = os.path.join(FOLDER_PATH, sample_file)
print(f"Demo: '{sample_file}' is recognized as -> {recognize_face(sample_path)}")

# ---------------------------------------------------------------------------
# VISUALIZATION
# ---------------------------------------------------------------------------
print("Generating visual results and graph...")

fig = plt.figure(figsize=(12, 10))

# Part A: 5 test faces with predicted vs real label
for i in range(5):
    ax = fig.add_subplot(2, 5, i + 1)
    ax.imshow(X_test[i].reshape(IMG_SIZE, IMG_SIZE), cmap="gray")
    guessed, actual = predictions[i], y_test[i]
    color = "green" if guessed == actual else "red"
    ax.set_title(f"Guess: {guessed}\nReal: {actual}", color=color, fontsize=9)
    ax.axis("off")

# Part B: Confusion matrix
ax_cm = fig.add_subplot(2, 1, 2)
ConfusionMatrixDisplay.from_predictions(
    y_test, predictions, ax=ax_cm, cmap="Blues",
    xticks_rotation=90, colorbar=True,
)
ax_cm.set_title(f"Confusion Matrix (Accuracy: {accuracy * 100:.1f}%)")

plt.tight_layout()
plt.savefig("results.png", dpi=150)   # also save for your report
plt.show()
