import boto3
import os

bucket_name = "ava-raw-data"
local_base = "videos"
splits = ["train", "test"]

os.makedirs(local_base, exist_ok=True)
s3 = boto3.client("s3")

for split in splits:
    local_dir = os.path.join(local_base, split)
    os.makedirs(local_dir, exist_ok=True)

    response = s3.list_objects_v2(Bucket=bucket_name, Prefix=f"{split}/")
    for obj in response.get("Contents", []):
        key = obj["Key"]
        file_name = os.path.basename(key)
        if file_name:
            local_path = os.path.join(local_dir, file_name)
            if not os.path.exists(local_path):  
                print(f"⬇️ Downloading {key} → {local_path}")
                s3.download_file(bucket_name, key, local_path)
                print(f"✅ Downloaded {file_name}")
