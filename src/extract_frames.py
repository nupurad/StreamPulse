import cv2
import os

input_base = "videos"
output_base = "data/frames"
fps_rate = 1  # 1 frame per second

video_exts = [".mp4", ".mkv", ".avi", ".mov", ".webm"]

def extract_frames(video_path, save_dir, fps_rate=1):
    os.makedirs(save_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps == 0 or not cap.isOpened():
        print(f"❌ Could not open {video_path}")
        return

    frame_interval = int(fps / fps_rate)
    frame_count = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % frame_interval == 0:
            frame_name = f"frame_{saved_count:04d}.jpg"
            cv2.imwrite(os.path.join(save_dir, frame_name), frame)
            saved_count += 1
        frame_count += 1

    cap.release()
    print(f"✅ Extracted {saved_count} frames from {os.path.basename(video_path)}")

#process train/test videos
for split in ["train", "test"]:
    input_dir = os.path.join(input_base, split)
    output_dir = os.path.join(output_base, split)
    os.makedirs(output_dir, exist_ok=True)

    for video_file in os.listdir(input_dir):
        if any(video_file.lower().endswith(ext) for ext in video_exts):
            video_path = os.path.join(input_dir, video_file)
            save_dir = os.path.join(output_dir, os.path.splitext(video_file)[0])
            extract_frames(video_path, save_dir, fps_rate)
