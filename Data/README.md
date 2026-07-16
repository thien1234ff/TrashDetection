# Dataset Setup Guide (Hướng dẫn cấu hình dữ liệu)

This directory serves as the documentation for preparing the **Garbage Classification (Trash Detection)** dataset.

## 1. Dataset Overview (Tổng quan Bộ dữ liệu)
The dataset used in this study is the **Garbage Detection – 6 categories** format exported in the YOLOv8 format:
- **Classes**: `BIODEGRADABLE`, `CARDBOARD`, `GLASS`, `METAL`, `PAPER`, `PLASTIC`
- **Total Images**: 7,324 train images, 2,098 validation images.
- **Label Format**: YOLO txt format (`class_id x_center y_center width height` normalized in $[0, 1]$).

---

## 2. Acquisition Instructions (Hướng dẫn Tải về)

### Option A: Roboflow / Kaggle (Recommended)
You can acquire the dataset from the public Kaggle link or Roboflow:
- **Kaggle**: [Garbage Detection - 6 classes (YOLO format)](https://www.kaggle.com/datasets/viswaprakash1990/garbage-detection)
- **Roboflow**: [Waste Detection Project](https://universe.roboflow.com/viswaprakash1990/garbage-detection)

### Option B: Local Extraction
If you are working in the default development environment, the zipped dataset is located at:
- `Data/waste detection.v3i.yolov8.zip` (264 MB)
- Extract this archive directly into `Data/Data/GARBAGE CLASSIFICATION/` or map it using the settings inside `src/preprocessor.py`.

---

## 3. Directory Structure (Cấu trúc thư mục)
To run the Active Learning pipeline and local Streamlit app successfully, arrange the dataset directories as follows:

```text
TrashDetection/
├── Data/
│   └── Data/
│       └── GARBAGE CLASSIFICATION/
│           ├── train/
│           │   ├── images/      # Contains .jpg training images
│           │   └── labels/      # Contains .txt annotation files
│           ├── valid/
│           │   ├── images/      # Contains validation images
│           │   └── labels/      # Contains validation label files (if any)
│           └── test/
│               ├── images/
│               └── labels/
```

*Note: The `preprocessor.py` file is configured to automatically discover the dataset under `Data/Data/GARBAGE CLASSIFICATION` or local folders. If your directory is different, pass the custom path to `get_default_dataset_paths(custom_root)`.*
