import cv2
import os
import numpy as np
from sklearn.decomposition import PCA
from sklearn.svm import SVC
import joblib

data = []
labels = []
names = []

base = "faces"

for idx, person in enumerate(os.listdir(base)):
    names.append(person)
    person_folder = os.path.join(base, person)
    for file in os.listdir(person_folder):
        img = cv2.imread(os.path.join(person_folder, file), cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (50, 50))  # (height=50, width=50)
        data.append(img.flatten())
        labels.append(idx)

data = np.array(data)
labels = np.array(labels)

# PCA
pca = PCA(n_components=50, whiten=True)
data_pca = pca.fit_transform(data)

# SVM
svm = SVC(kernel="linear", probability=True)
svm.fit(data_pca, labels)

# Save
joblib.dump(pca, "pca_model.pkl")
joblib.dump(svm, "svm_model.pkl")
joblib.dump(names, "target_names.pkl")

print("Hazırdır! Model sənin üzünlə öyrədildi!")
