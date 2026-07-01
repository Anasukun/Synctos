import os
from huggingface_hub import snapshot_download

HUGGINGFACE_SOURCES = [
    "jherng/malaysian-sign-language",
    "PishangShedappp/malaysian-sign-language-dataset-v1"
]

RAW_DIR = "data/raw/huggingface"
REPORT_DIR = "outputs/reports"
REPORT_FILE = os.path.join(REPORT_DIR, "dataset_pull_huggingface_status.log")

def pull_datasets():
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)
    
    with open(REPORT_FILE, "w") as f:
        for ds in HUGGINGFACE_SOURCES:
            f.write(f"Source: {ds} - Status: started\n")
            print(f"Attempting to pull: {ds}")
            try:
                # Prioritize 'nama' datasets
                print(f"Prioritizing files matching '*nama*' for {ds}...")
                snapshot_download(repo_id=ds, repo_type="dataset", local_dir=os.path.join(RAW_DIR, ds.split("/")[-1]), allow_patterns=["*nama*", "*Nama*", "*NAMA*"])
                
                # Try downloading the dataset snapshot (the rest)
                print(f"Downloading the rest for {ds}...")
                download_path = snapshot_download(repo_id=ds, repo_type="dataset", local_dir=os.path.join(RAW_DIR, ds.split("/")[-1]))
                f.write(f"Source: {ds} - Status: downloaded (Path: {download_path})\n")
                print(f"Successfully downloaded {ds}")
            except Exception as e:
                err_msg = str(e).lower()
                if "401" in err_msg or "403" in err_msg or "unauthorized" in err_msg:
                    f.write(f"Source: {ds} - Status: restricted\n")
                    print(f"Restricted access for {ds}")
                elif "404" in err_msg or "not found" in err_msg:
                    f.write(f"Source: {ds} - Status: not_found\n")
                    print(f"Not found: {ds}")
                else:
                    f.write(f"Source: {ds} - Status: failed (Reason: {str(e)})\n")
                    print(f"Failed to download {ds}: {e}")

if __name__ == "__main__":
    pull_datasets()
