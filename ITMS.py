#Kinldy run this code in google colab
!pip -q install ultralytics opencv-python pandas matplotlib

from google.colab import files
uploaded = files.upload()  # choose your .mp4 file
video_path = next(iter(uploaded))  # first uploaded filename
print("Using video:", video_path)

import cv2, pandas as pd, matplotlib.pyplot as plt
from ultralytics import YOLO

# ---- Inputs ----
VIDEO_IN = video_path          # from upload cell
VIDEO_OUT = "tracked_output.mp4"
MODEL = "yolov8n.pt"

# Vehicle classes in COCO: bicycle(1), car(2), motorcycle(3), bus(5), truck(7)
VEH = {1:"bicycle", 2:"car", 3:"motorcycle", 5:"bus", 7:"truck"}

model = YOLO(MODEL)  # COCO-pretrained
cap = cv2.VideoCapture(VIDEO_IN)
w, h = int(cap.get(3)), int(cap.get(4))
fps = cap.get(cv2.CAP_PROP_FPS) or 30
out = cv2.VideoWriter(VIDEO_OUT, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

LINE_Y = int(h * 0.65)      # counting line (horizontal)
counted_ids = set()
counts = {k:0 for k in VEH.values()}
timeline = []  # (t, total)

while True:
    ok, frame = cap.read()
    if not ok: break

    # Tracking keeps consistent IDs across frames (ByteTrack/BoT-SORT supported) [web:3]
    res = model.track(frame, persist=True, verbose=False, conf=0.25)[0]

    # draw counting line
    cv2.line(frame, (0, LINE_Y), (w, LINE_Y), (0,255,255), 2)

    if res.boxes is not None and res.boxes.id is not None:
        ids = res.boxes.id.int().tolist()
        cls = res.boxes.cls.int().tolist()
        xyxy = res.boxes.xyxy.int().tolist()

        for tid, c, (x1,y1,x2,y2) in zip(ids, cls, xyxy):
            if c not in VEH:
                continue
            cx, cy = (x1+x2)//2, (y1+y2)//2

            # count only once when crossing line
            if tid not in counted_ids and cy >= LINE_Y:
                counted_ids.add(tid)
                counts[VEH[c]] += 1

            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
            cv2.putText(frame, f"{VEH[c]} #{tid}", (x1, max(20,y1-5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
            cv2.circle(frame, (cx,cy), 3, (0,0,255), -1)

    total = sum(counts.values())
    t = cap.get(cv2.CAP_PROP_POS_MSEC)/1000.0
    timeline.append((t, total))

    cv2.putText(frame, f"Total: {total}  " + "  ".join([f"{k}:{v}" for k,v in counts.items()]),
                (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    out.write(frame)

cap.release(); out.release()

df = pd.DataFrame(timeline, columns=["time_s","total_count"])
df.to_csv("counts_timeline.csv", index=False)

plt.figure(figsize=(8,4))
plt.plot(df["time_s"], df["total_count"])
plt.title("Cumulative vehicle count over time")
plt.xlabel("Time (s)"); plt.ylabel("Count"); plt.grid(True)
plt.show()

print("Final counts:", counts)
print("Saved:", VIDEO_OUT, "and counts_timeline.csv")

import matplotlib.pyplot as plt

# Filter out categories with zero counts for the pie chart
pie_data = {k: v for k, v in counts.items() if v > 0}

if pie_data:
    labels = pie_data.keys()
    sizes = pie_data.values()

    fig1, ax1 = plt.subplots(figsize=(8, 8))
    ax1.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90, textprops={'fontsize': 14})
    ax1.axis('equal')  # Equal aspect ratio ensures that pie is drawn as a circle.
    plt.title('Distribution of Vehicle Types', fontsize=16)
    plt.show()
else:
    print("No vehicles were counted to display in a pie chart.")

# this code is for another chart
df['new_vehicles'] = df['total_count'].diff().fillna(0)

plt.figure(figsize=(10, 5))
plt.plot(df['time_s'], df['new_vehicles'])
plt.title('New Vehicle Detections Per Time Interval')
plt.xlabel('Time (s)')
plt.ylabel('New Vehicles Detected')
plt.grid(True)
plt.show()
