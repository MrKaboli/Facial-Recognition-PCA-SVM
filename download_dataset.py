import os
import ssl
import cv2
import numpy as np
from sklearn.datasets import fetch_olivetti_faces

# Workaround for SSL certificate errors on some Mac setups
ssl._create_default_https_context = ssl._create_unverified_context

FOLDER_NAME = "dataset"
NUM_PEOPLE = 20          # 20 people x 10 images = 200 images
IMAGES_PER_PERSON = 10

os.makedirs(FOLDER_NAME, exist_ok=True)

print("Downloading dataset from the internet...")
dataset = fetch_olivetti_faces()
images = dataset.images   # shape (400, 64, 64), values 0-1
labels = dataset.target   # person IDs 0-39

saved = 0
counts = {}

for img, person_id in zip(images, labels):
    if person_id >= NUM_PEOPLE:
        continue
    counts[person_id] = counts.get(person_id, 0) + 1
    if counts[person_id] > IMAGES_PER_PERSON:
        continue

    pixel_array = (img * 255).astype(np.uint8)
    filename = f"Subject{person_id}_{counts[person_id]}.png"
    cv2.imwrite(os.path.join(FOLDER_NAME, filename), pixel_array)
    saved += 1

print(f"Success! {saved} labeled images saved to the '{FOLDER_NAME}' folder.")
