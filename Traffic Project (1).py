#!/usr/bin/env python
# coding: utf-8

# In[1]:


get_ipython().system('pip install ultralytics opencv-python numpy')


# In[3]:


import cv2
import numpy as np
from ultralytics import YOLO


# In[5]:


# Path to ONE video clip
VIDEO_PATH = "C:\\Users\\balas\\Downloads\\traffic_clips\\Bellevue_150th_Newport__2017-09-11_15-08-32\\clip_047.mp4"   # <-- change this

# YOLO model (CPU-friendly)
MODEL_NAME = "yolov8n.pt"

# Detection confidence
CONF_THRES = 0.25

# Sample 1 frame per second
SAMPLE_FPS = 1

# COCO vehicle classes
# 2=car, 3=motorcycle, 5=bus, 7=truck
VEHICLE_CLASSES = {2, 3, 5, 7}


# In[7]:


model = YOLO(MODEL_NAME)
print("Model loaded successfully")


# In[9]:


cap = cv2.VideoCapture(VIDEO_PATH)

if not cap.isOpened():
    raise RuntimeError("❌ Cannot open video file")

fps = cap.get(cv2.CAP_PROP_FPS)
frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)

print("FPS:", fps)
print("Total frames:", frame_count)

if fps > 0 and frame_count > 0:
    duration = frame_count / fps
else:
    duration = 5.0  # fallback

print("Clip duration (sec):", duration)


# In[11]:


sample_times = np.arange(0, duration, 1.0 / SAMPLE_FPS)
print("Frame sampling times (sec):", sample_times)


# In[13]:


vehicle_counts = []

for t in sample_times:
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ret, frame = cap.read()
    
    if not ret or frame is None:
        print(f"Frame at {t:.1f}s not read")
        continue

    results = model.predict(frame, conf=CONF_THRES, verbose=False)
    r = results[0]

    count = 0
    if r.boxes is not None:
        class_ids = r.boxes.cls.cpu().numpy().astype(int)
        for cid in class_ids:
            if cid in VEHICLE_CLASSES:
                count += 1

    vehicle_counts.append(count)
    print(f"Time {t:.1f}s → Vehicles detected: {count}")


# In[15]:


cap.release()


# In[17]:


if vehicle_counts:
    avg_count = sum(vehicle_counts) / len(vehicle_counts)
    print("================================")
    print("Frames sampled:", len(vehicle_counts))
    print("Vehicle counts per frame:", vehicle_counts)
    print("Average vehicles in this clip:", round(avg_count, 2))
else:
    print("No frames processed")


# In[21]:


import time


# In[23]:


MODEL_NAME = "yolov8n.pt"        # yolov8n is best for CPU
CONF_THRES = 0.25
SAMPLE_FPS = 1                  # 1 fps => ~5 frames per 5-sec clip

# COCO vehicle class IDs: 2=car, 3=motorcycle, 5=bus, 7=truck
VEHICLE_CLASSES = {2, 3, 5, 7}

# Your dataset size (update if different)
CLIPS_PER_DAY = 168
DAYS = 7
TOTAL_CLIPS = CLIPS_PER_DAY * DAYS  # 1176


# In[25]:


t0 = time.perf_counter()
model = YOLO(MODEL_NAME)
t1 = time.perf_counter()
print(f"Model loaded in {t1 - t0:.2f} seconds")


# In[27]:


def process_one_clip(video_path: str):
    # --- Open video ---
    t_open0 = time.perf_counter()
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    t_open1 = time.perf_counter()

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)

    if fps and fps > 0 and frame_count and frame_count > 0:
        duration = frame_count / fps
    else:
        duration = 5.0  # fallback for short clips

    sample_times = np.arange(0, duration, 1.0 / SAMPLE_FPS)

    # --- Process frames ---
    frame_counts = []
    decode_time = 0.0
    infer_time = 0.0
    count_time = 0.0
    frames_used = 0

    t_total0 = time.perf_counter()

    for t in sample_times:
        # Seek & decode
        td0 = time.perf_counter()
        cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
        ret, frame = cap.read()
        td1 = time.perf_counter()
        decode_time += (td1 - td0)

        if not ret or frame is None:
            continue

        frames_used += 1

        # Inference
        ti0 = time.perf_counter()
        results = model.predict(frame, conf=CONF_THRES, verbose=False)
        ti1 = time.perf_counter()
        infer_time += (ti1 - ti0)

        # Counting
        tc0 = time.perf_counter()
        r = results[0]
        vehicle_count = 0
        if r.boxes is not None and len(r.boxes) > 0:
            cls_ids = r.boxes.cls.cpu().numpy().astype(int)
            vehicle_count = int(np.isin(cls_ids, list(VEHICLE_CLASSES)).sum())
        tc1 = time.perf_counter()
        count_time += (tc1 - tc0)

        frame_counts.append(vehicle_count)

    cap.release()
    t_total1 = time.perf_counter()

    avg_count = float(np.mean(frame_counts)) if frame_counts else float("nan")

    return {
        "open_time_sec": (t_open1 - t_open0),
        "total_time_sec": (t_total1 - t_total0),
        "decode_time_sec": decode_time,
        "infer_time_sec": infer_time,
        "count_time_sec": count_time,
        "frames_used": frames_used,
        "avg_vehicle_count": avg_count,
        "frame_counts": frame_counts
    }

stats = process_one_clip(VIDEO_PATH)

print("=== ONE CLIP BENCHMARK ===")
print(f"Clip: {VIDEO_PATH}")
print(f"Frames used: {stats['frames_used']}")
print(f"Per-frame counts: {stats['frame_counts']}")
print(f"Avg vehicles/clip: {stats['avg_vehicle_count']:.2f}\n")

print("--- Timing breakdown ---")
print(f"Open time      : {stats['open_time_sec']:.3f} s")
print(f"Decode time    : {stats['decode_time_sec']:.3f} s")
print(f"Inference time : {stats['infer_time_sec']:.3f} s")
print(f"Count time     : {stats['count_time_sec']:.3f} s")
print(f"TOTAL per clip : {stats['total_time_sec']:.3f} s")


# In[1]:


import os
import csv
import time
import cv2
import numpy as np
from ultralytics import YOLO


# In[3]:


DATASET_DIR = "C:\\Users\\balas\\Downloads\\dataset"              # contains Day 1..Day 7 folders + labels.csv
LABELS_CSV = os.path.join(DATASET_DIR, "labels.csv")
COUNTS_CSV = os.path.join(DATASET_DIR, "counts.csv")

MODEL_NAME = "yolov8n.pt"            # best for CPU
CONF_THRES = 0.25
SAMPLE_FPS = 1                       # 1 => ~5 frames per 5-sec clip (your case)

# COCO vehicle classes
VEHICLE_CLASSES = {2, 3, 5, 7}       # car, motorcycle, bus, truck


# In[5]:


t0 = time.perf_counter()
model = YOLO(MODEL_NAME)
t1 = time.perf_counter()
print(f"✅ Model loaded in {t1-t0:.2f} seconds")


# In[7]:


def avg_vehicles_in_clip(video_full_path: str, sample_fps=1, conf=0.25):
    cap = cv2.VideoCapture(video_full_path)
    if not cap.isOpened():
        return None, 0  # avg_count, frames_used

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)

    if fps and fps > 0 and frame_count and frame_count > 0:
        duration = frame_count / fps
    else:
        duration = 5.0  # fallback

    sample_times = np.arange(0, max(duration, 0.1), 1.0 / sample_fps)

    counts = []
    frames_used = 0

    for t in sample_times:
        cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue

        frames_used += 1

        results = model.predict(frame, conf=conf, verbose=False)
        r = results[0]

        vehicle_count = 0
        if r.boxes is not None and len(r.boxes) > 0:
            cls_ids = r.boxes.cls.cpu().numpy().astype(int)
            vehicle_count = int(np.isin(cls_ids, list(VEHICLE_CLASSES)).sum())

        counts.append(vehicle_count)

    cap.release()

    if len(counts) == 0:
        return 0.0, frames_used

    return float(np.mean(counts)), frames_used


# In[9]:


start = time.perf_counter()

# Hour aggregation containers
hour_sum = {h: 0.0 for h in range(24)}
hour_n   = {h: 0   for h in range(24)}

processed = 0
missing = 0

with open(LABELS_CSV, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    rows = list(reader)

print("Total label rows:", len(rows))

with open(COUNTS_CSV, "w", newline="", encoding="utf-8") as out:
    writer = csv.writer(out)
    writer.writerow(["video_path", "day", "hour", "avg_vehicle_count", "frames_used"])

    for i, row in enumerate(rows, start=1):
        video_path = row["video_path"]     # like "Day 1/clip (1).mp4"
        day = row["day"]                   # like "Day 1"
        hour = int(row["hour"])

        full_path = os.path.join(DATASET_DIR, video_path)

        if not os.path.exists(full_path):
            missing += 1
            writer.writerow([video_path, day, hour, "", 0])
            continue

        avg_count, frames_used = avg_vehicles_in_clip(full_path, sample_fps=SAMPLE_FPS, conf=CONF_THRES)
        processed += 1

        writer.writerow([video_path, day, hour, f"{avg_count:.4f}", frames_used])

        # Update hour stats
        hour_sum[hour] += avg_count
        hour_n[hour] += 1

        # Progress print every 50 clips
        if i % 50 == 0:
            elapsed = time.perf_counter() - start
            print(f"Processed {i}/{len(rows)} clips | elapsed {elapsed/60:.1f} min")

end = time.perf_counter()

print("\n✅ Done!")
print("Processed clips:", processed)
print("Missing clips:", missing)
print(f"counts.csv saved to: {COUNTS_CSV}")
print(f"Total time: {(end-start)/60:.2f} minutes")


# In[12]:


hour_avg = {}
valid_hours = []

print("\n=== Hour-wise Weekly Average Vehicles ===")
for h in range(24):
    if hour_n[h] > 0:
        avg = hour_sum[h] / hour_n[h]
        hour_avg[h] = avg
        valid_hours.append(h)
        print(f"Hour {h:02d}: avg = {avg:.3f}  (samples = {hour_n[h]})")
    else:
        print(f"Hour {h:02d}: no samples")

if valid_hours:
    peak_hour = max(valid_hours, key=lambda x: hour_avg[x])
    off_hour  = min(valid_hours, key=lambda x: hour_avg[x])

    print("\n=== FINAL RESULT ===")
    print(f"Peak hour    : {peak_hour:02d}:00  (avg vehicles = {hour_avg[peak_hour]:.3f})")
    print(f"Off-peak hour: {off_hour:02d}:00  (avg vehicles = {hour_avg[off_hour]:.3f})")
else:
    print("No valid hours to compute peak/off-peak.")


# In[ ]:




