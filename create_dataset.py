import cv2, os

video_path = "videos/known_face_video.mp4"
save_path = "dataset/1"
os.makedirs(save_path, exist_ok=True)

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
cap = cv2.VideoCapture(video_path)

count = 0

while True:
    ret, frame = cap.read()
    if not ret or count >= 30:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.2, 5)

    for (x,y,w,h) in faces:
        roi = gray[y:y+h, x:x+w]
        roi = cv2.resize(roi, (100, 100))
        count += 1
        cv2.imwrite(f"{save_path}/{count}.jpg", roi)

cap.release()
print("✅ Saved", count, "known face images.")
