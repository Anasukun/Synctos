import os
import json

KAGGLE_SOURCES = [
    "pradeepisawasan/malaysian-sign-language-msl-image-dataset"
]

RAW_DIR = "data/raw/kaggle"
REPORT_DIR = "outputs/reports"
REPORT_FILE = os.path.join(REPORT_DIR, "dataset_pull_kaggle_status.log")

def pull_datasets():
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)
    
    # Check for credentials
    kaggle_json_path = os.path.expanduser("~/.kaggle/kaggle.json")
    has_creds = os.path.exists(kaggle_json_path)

    with open(REPORT_FILE, "w") as f:
        for ds in KAGGLE_SOURCES:
            f.write(f"Source: {ds} - Status: started\n")
            print(f"Attempting to pull: {ds}")
            
            if not has_creds:
                f.write(f"Source: {ds} - Status: credentials_missing\n")
                print(f"Kaggle credentials missing. Skipping automated download for {ds}.")
                continue
                
            try:
                import kaggle
                kaggle.api.authenticate()
                kaggle.api.dataset_download_files(ds, path=os.path.join(RAW_DIR, ds.split("/")[-1]), unzip=True)
                f.write(f"Source: {ds} - Status: downloaded\n")
                print(f"Successfully downloaded {ds}")
            except Exception as e:
                err_msg = str(e).lower()
                if "403" in err_msg:
                    f.write(f"Source: {ds} - Status: restricted\n")
                elif "404" in err_msg:
                    f.write(f"Source: {ds} - Status: not_found\n")
                else:
                    f.write(f"Source: {ds} - Status: failed\n")
                print(f"Failed to download {ds}: {e}")

if __name__ == "__main__":
    pull_datasets()
