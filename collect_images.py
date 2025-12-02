import cv2
import os

name = "Taleh"   # buraya adını yaz
folder = f"faces/{name}"

os.makedirs(folder, exist_ok=True)

cap = cv2.VideoCapture(0)

count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    cv2.imshow("Çəkiliş - Q bas çıxmaq üçün", frame)

    # hər 5 frame-dən bir şəkil saxla
    if count % 5 == 0:
        face_path = f"{folder}/{count}.jpg"
        cv2.imwrite(face_path, gray)
        print("Saved:", face_path)

    count += 1

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
