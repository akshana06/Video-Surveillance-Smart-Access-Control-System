# train_model.py
import cv2
import os
import numpy as np

faces = []
ids = []

dataset_path = "dataset"

for dir_name in os.listdir(dataset_path):
    person_path = os.path.join(dataset_path, dir_name)
    if not os.path.isdir(person_path):
        continue
    label = int(dir_name)
    for filename in os.listdir(person_path):
        if filename.endswith(".jpg"):
            img_path = os.path.join(person_path, filename)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            faces.append(img)
            ids.append(label)

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.train(faces, np.array(ids))
recognizer.save("trainer.yml")

print("✅ Model trained and saved as trainer.yml")
