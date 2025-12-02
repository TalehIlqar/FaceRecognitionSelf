import cv2
import joblib
import numpy as np

# Modelləri yüklə
pca = joblib.load("pca_model.pkl")
svm = joblib.load("svm_model.pkl")
target_names = joblib.load("target_names.pkl")

# Kamera aç
cap = cv2.VideoCapture(0)

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]

        # LFW şəkilləri 37x50 olur
        face_resized = cv2.resize(face, (50, 50))
        face_flat = face_resized.reshape(1, -1)

        # PCA + SVM
        face_pca = pca.transform(face_flat)
        pred = svm.predict(face_pca)[0]
        name = target_names[pred]

        # Çərçivə və ad
        cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
        cv2.putText(frame, name, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)

    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
