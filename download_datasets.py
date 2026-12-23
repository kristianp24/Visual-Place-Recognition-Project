URLS = {
    "tokyo_xs": "https://drive.google.com/file/d/1wnpSUrrsQMK8kcoPwIKoS7N8keFakpRv/view?usp=drive_link",
    "sf_xs": "https://drive.google.com/file/d/1_5IdCqejfXozIiyLk-nOvF7boqGysylG/view?usp=drive_link",
    "gsv_xs": "https://drive.google.com/file/d/1dYvpHYgrCnl-spS3ku_RgAUy6P3jZPcv/view?usp=drive_link",
    "svox": "https://drive.google.com/file/d/1aM_UiLedElNkF_qoVfvpgy-iOD4tYV6n/view?usp=drive_link"
}

import os
import gdown
import shutil

os.makedirs("data", exist_ok=True)
for dataset_name, url in URLS.items():
    print(f"Downloading {dataset_name}")
    zip_filepath = f"data/{dataset_name}.zip"
    gdown.download(url, zip_filepath, fuzzy=True)
    shutil.unpack_archive(zip_filepath, extract_dir="data")
    os.remove(zip_filepath)