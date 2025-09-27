from kaggle import KaggleApi
import os

# Authenticate using your Kaggle credentials (ensure KAGGLE_USERNAME and KAGGLE_KEY are set or kaggle.json is available)
api = KaggleApi()
api.authenticate()

# Ensure output directories exist
os.makedirs("datasets", exist_ok=True)

# Download and unzip dataset files into the target directories
api.dataset_download_files("shashwatwork/web-page-phishing-detection-dataset", path="datasets", unzip=True)
api.dataset_download_files("taruntiwarihp/phishing-site-urls", path="datasets", unzip=True)

print("Path to dataset files A:", os.path.abspath("datasets"))
print("Path to dataset files B:", os.path.abspath("datasets"))
