import os
import csv
import re

FRAMES_DIR = r"D:\StreamPulse\src\data\frames"

#output CSV file
OUTPUT_CSV = r"D:\StreamPulse\src\data\video_frames_metadata.csv"

def extract_frame_number(filename):
    #extract the number from "frame_0001.jpg"
    match = re.search(r'(\d+)', filename)
    return int(match.group(1)) if match else -1

def build_csv():
    rows = []

    for split in os.listdir(FRAMES_DIR):
        split_path = os.path.join(FRAMES_DIR, split)
        if not os.path.isdir(split_path):
            continue
        
        for video_id in os.listdir(split_path):
            video_path = os.path.join(split_path, video_id)
            if not os.path.isdir(video_path):
                continue

            for frame_file in sorted(os.listdir(video_path)):
                if frame_file.lower().endswith((".jpg", ".png")):
                    frame_number = extract_frame_number(frame_file)
                    frame_path = os.path.join(video_path, frame_file)
                    rows.append([video_id, split, frame_path, frame_number])

    #write to CSV
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["video_id", "split", "frame_path", "frame_number"])
        writer.writerows(rows)

    print(f"CSV saved to {OUTPUT_CSV} with {len(rows)} rows.")

if __name__ == "__main__":
    build_csv()
