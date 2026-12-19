
import os

# Move KaggleHub cache to E drive BEFORE importing kagglehub
os.environ["KAGGLEHUB_CACHE"] = r"E:neural project\kaggle_cache"

import kagglehub

path = kagglehub.dataset_download(
    "imadeddinedjerarda/mrl-eye-dataset"
)

print("Dataset downloaded successfully!")
print("Dataset location:", path)
