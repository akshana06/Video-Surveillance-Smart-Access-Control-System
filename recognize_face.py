import cv2
import os
import numpy as np
import datetime
import webbrowser
from tkinter import Tk
from tkinter.filedialog import askopenfilename
from urllib.parse import quote

# === File Picker ===
Tk().withdraw()
video_path = askopenfilename(
    title="Select a video file",
    filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv")]
)

if not video_path:
    print("❌ No video selected. Exiting.")
    exit()

# === Setup ===
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer.yml")
face_cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(face_cascade_path)

person_details = {
    1: {"name": "Mr.John", "post": "Manager", "gender": "Male", "access": "Yes"}
}

cap = cv2.VideoCapture(video_path)

os.makedirs("known", exist_ok=True)
os.makedirs("unknown", exist_ok=True)

frame_count = 0
report_rows = []
known_detected = False
unknown_opened = False

print("\n➡️  Starting face recognition…")

def path_for_html(p):
    return p.replace("\\", "/")

def generate_link(name, post, gender, confidence, timestamp, dataset, detected):
    return f'''<a href="known.html?name={quote(name)}&post={quote(post)}&gender={quote(gender)}&access=YES&confidence={confidence}&timestamp={quote(timestamp)}&dataset={quote(dataset)}&detected={quote(detected)}">{name}</a>'''

while True:
    ret, frame = cap.read()
    if not ret:
        print(f"[⛔] End of video stream.")
        break

    frame_count += 1
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    frame_ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if len(faces) == 0:
        print(f"[🔍] Frame {frame_count}: No face found.")
        report_rows.append({
            "frame": frame_count,
            "status": "no-face",
            "name": "-",
            "confidence": "-",
            "image": None,
            "timestamp": frame_ts
        })
        continue

    print(f"[👀] Frame {frame_count}: {len(faces)} face(s) detected.")

    for (x, y, w, h) in faces:
        if w < 50 or h < 50 or w > 300 or h > 300:
            print(f"[🚫] Frame {frame_count}: Face too small, skipping.")
            continue

        face_img = gray[y:y+h, x:x+w]
        try:
            label, confidence = recognizer.predict(face_img)
        except:
            print(f"[❌] Frame {frame_count}: Prediction failed.")
            continue

        confidence = round(confidence, 2)

        if confidence < 80 and label in person_details:
            name = person_details[label]["name"]
            post = person_details[label]["post"]
            gender = person_details[label]["gender"]
            known_detected = True
            print(f"[✅] Frame {frame_count}: Known ({name}) | Confidence: {confidence}")
            filename = f"known/known_{frame_count}.jpg"
            cv2.imwrite(filename, frame)
            report_rows.append({
                "frame": frame_count,
                "status": "known",
                "name": name,
                "confidence": confidence,
                "image": filename,
                "timestamp": frame_ts,
                "post": post,
                "gender": gender,
                "dataset": f"dataset/{label}/2.jpg",
                "detected": filename
            })
        else:
            print(f"[⚠️] Frame {frame_count}: Unknown face | Confidence: {confidence}")
            filename = f"unknown/unknown_{frame_count}.jpg"
            cv2.imwrite(filename, frame)
            cv2.imwrite("unknown/latest.jpg", frame)
            report_rows.append({
                "frame": frame_count,
                "status": "unknown",
                "name": "Unknown",
                "confidence": confidence,
                "image": filename,
                "timestamp": frame_ts
            })
            if not unknown_opened:
                webbrowser.open("unknown.html")
                unknown_opened = True

cap.release()
print("\n✅ Video processing complete.")

# === Auto-generate HTML report ===
REPORT_HTML = "summary_report.html"
html_rows = []

for r in report_rows:
    img_html = "-"
    if r["image"] and os.path.exists(r["image"]):
        img_src = path_for_html(r["image"])
        img_html = f'<img src="{img_src}" style="width:160px;border-radius:6px">'

    if r["status"].lower() == "known":
        name_display = generate_link(
            r["name"],
            r.get("post", "-"),
            r.get("gender", "-"),
            r["confidence"],
            r["timestamp"],
            r.get("dataset", ""),
            r.get("detected", "")
        )
    else:
        name_display = r["name"]

    row = f"""
    <tr>
      <td>{r['frame']}</td>
      <td>{r['status'].capitalize()}</td>
      <td>{name_display}</td>
      <td>{r['confidence']}</td>
      <td>{img_html}</td>
      <td>{r['timestamp']}</td>
    </tr>"""
    html_rows.append(row)

html_content = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Face Recognition Full Report</title>
  <style>
    body{{font-family:Arial;background:#f7f7f7;padding:16px}}
    h1{{background:#222;color:#fff;padding:12px;border-radius:6px}}
    table{{width:100%;border-collapse:collapse;margin-top:12px}}
    th,td{{border:1px solid #ddd;padding:8px;text-align:left}}
    th{{background:#f0f0f0}}
    img{{box-shadow:0 2px 6px rgba(0,0,0,.12)}}
  </style>
</head>
<body>
  <h1>Face Recognition Full Frame Report</h1>
  <p>Generated: {datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</p>

  <table>
    <thead>
      <tr>
        <th>Frame</th><th>Status</th><th>Name</th><th>Confidence</th><th>Image</th><th>Timestamp</th>
      </tr>
    </thead>
    <tbody>
      {''.join(html_rows)}
    </tbody>
  </table>
</body>
</html>"""

with open(REPORT_HTML, "w", encoding="utf-8") as f:
    f.write(html_content)

print(f"📄 Report generated and opened: {REPORT_HTML}")
if known_detected:
    webbrowser.open(REPORT_HTML)
