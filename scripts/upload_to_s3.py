import boto3
import requests
import os

#configuration
bucket_name = "ava-raw-data"   
train_list = "train_videos.txt"  
test_list = "test_videos.txt"    

#dataset resource URLs
download_base_train = "https://s3.amazonaws.com/ava-dataset/trainval/"
download_base_test  = "https://s3.amazonaws.com/ava-dataset/test/"

local_dir = "tmp_videos"
os.makedirs(local_dir, exist_ok=True)

#connecting to s3
s3 = boto3.client("s3")

def download_and_upload(file_name, base_url, split):
    url = f"{base_url}{file_name}"
    local_path = os.path.join(local_dir, file_name)

    #downloading video
    print(f"Downloading {split}/{file_name} ...")
    r = requests.get(url, stream=True)
    if r.status_code == 200:
        with open(local_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
        print(f"✅ Downloaded {file_name}")
    else:
        print(f"❌ Failed to download {file_name}")
        return

    #uploading video to S3
    s3_key = f"{split}/{file_name}"
    print(f"Uploading {file_name} to s3://{bucket_name}/{s3_key}")
    s3.upload_file(local_path, bucket_name, s3_key)
    print(f"✅ Uploaded {file_name} to {split}/")

    #cleaning up local file
    os.remove(local_path)
    print(f"🗑️ Deleted local copy of {file_name}")

#train videos
train_count = 0
with open(train_list, "r") as f:
    for line in f:
        file_name = line.strip()
        if file_name:
            try:
                download_and_upload(file_name, download_base_train, "train")
                train_count += 1
                if train_count >= 9:
                    break
            except Exception as e:
                print(f"Error with {file_name}: {e}")

#test videos
test_count = 0
with open(test_list, "r") as f:
    for line in f:
        file_name = line.strip()
        if file_name:
            try:
                download_and_upload(file_name, download_base_test, "test")
                test_count += 1
                if test_count >= 2:
                    break
            except Exception as e:
                print(f"Error with {file_name}: {e}")
