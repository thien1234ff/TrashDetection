# ♻️ TrashDetection: Active Learning Pipeline with YOLOv8 for Recyclable Waste Classification
*(Quy trình Học Chủ Động kết hợp YOLOv8 trong Phân Loại Rác Thải Tái Chế)*

[![Python Version](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![YOLOv8](https://img.shields.io/badge/YOLO-v8-green.svg)](https://github.com/ultralytics/ultralytics)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-ff4b4b.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

An end-to-end, modularized computer vision pipeline implementing **Active Learning** (Uncertainty & Diversity-based query strategies) to train a **YOLOv8** model for recyclable waste classification, minimizing labeling costs while optimizing detection accuracy.

---

## 🏗️ System Pipeline Architecture (Kiến trúc Hệ thống)

The following Mermaid diagram visualizes the pool-based Active Learning loop implemented in this project:

```mermaid
graph TD
    A[Unlabeled Image Pool] -->|1. Sample Subset| B(Active YOLOv8 Scorer)
    B -->|2. Compute Uncertainty/Diversity Score| C{Query Strategy}
    C -->|Uncertainty Sampling| D[Top-K High Entropy/Gap Samples]
    C -->|Diversity Core-Set| E[Top-K Spatially Representative Samples]
    D --> F[Human Annotation / QA check]
    E --> F
    F -->|3. Update Labeled Dataset| G[(Labeled Train Subset)]
    G -->|4. Retrain/Fine-Tune| H[YOLOv8 Detector]
    H -->|5. Update Weights| B
    H -->|6. Static Validation| I{Evaluate mAP50-95}
```

---

## ✨ Outstanding Features (Tính năng nổi bật)
- **Modular Design**: Separates data loading (`preprocessor.py`), active queries (`sampler.py`), training wrappers (`train.py`), and visualization (`evaluation.py`).
- **Multiple Query Strategies**: Includes Uncertainty-based (mean confidence-gap), Diversity-based (K-Center Greedy Core-Set features), and Random Sampling control.
- **Robust Fallback Engine**: The interactive Streamlit Web UI features:
  - An **OpenCV contour-based pseudo-detector** to render boxes even if YOLO weights are missing.
  - A **Text NLP fallback** mapping typed labels (Vietnamese & English) to the 6 classes using similarity keyword overlap.
- **Production Ready**: Fully configures states (`.json`), history files (`.csv`), `.gitignore`, and detailed dependency versions.

---

## 📊 Experimental Results (Kết quả thực nghiệm)

All metrics below are validated on a fixed validation set of **2,098 images**.

### 1. Baseline Performance (Round 0 - 732 Labeled Images)
Before Active Learning iterations, the YOLOv8s baseline model trained on the initial seed set yields:

| Class (Lớp) | mAP50 | mAP50–95 |
| :--- | :---: | :---: |
| **All Classes** | **0.1170** | **0.0620** |
| BIODEGRADABLE | 0.4730 | 0.2630 |
| CARDBOARD | 0.0150 | 0.0070 |
| GLASS | 0.1830 | 0.0850 |
| METAL | 0.0290 | 0.0130 |
| PAPER | 0.0000 | 0.0000 |
| PLASTIC | 0.0020 | 0.0010 |

---

### 2. Active Learning vs. Random Sampling Efficiency
We compare the performance over 3 rounds. In each round, **K = 200** new images are selected and annotated.

#### Active Learning (Uncertainty Strategy):
| Round | Labeled Images | Precision | Recall | mAP50 | mAP50-95 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | 732 | **0.9261** | 0.0825 | 0.1172 | 0.0617 |
| **1** | 932 | 0.2390 | 0.2596 | 0.1959 | 0.1181 |
| **2** | 1132 | 0.3095 | 0.3027 | 0.2722 | 0.1620 |
| **3** | 1332 | 0.4121 | **0.3321** | **0.3377** | **0.2131** |

#### Random Sampling (Control Baseline):
| Round | Labeled Images | Precision | Recall | mAP50 | mAP50-95 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | 732 | **0.9261** | 0.0825 | 0.1172 | 0.0617 |
| **1** | 932 | 0.2265 | **0.2954** | 0.2066 | 0.1260 |
| **2** | 1132 | 0.4171 | 0.3041 | 0.3071 | 0.1953 |
| **3** | 1332 | **0.4407** | 0.3095 | 0.3295 | 0.2111 |

#### Direct mAP50-95 Comparison ($\Delta$ AL - Random):
- **Round 1 (932 Labeled)**: $\Delta = -0.0079$ (Random outperforms AL)
- **Round 2 (1132 Labeled)**: $\Delta = -0.0333$ (Random outperforms AL)
- **Round 3 (1332 Labeled)**: $\Delta = +0.0020$ (Active Learning surpasses Random)

---

## 🔬 Scientific & Technical Analysis (Phân tích Khoa học)

### 1. The Cold-Start Phenomenon in Active Learning (Hiện tượng Cold-Start)
During the initial iterations (Rounds 1 & 2), Random Sampling outperforms Uncertainty Active Learning. This behavior points to the **Cold-Start** issue:
- In early rounds, the feature representations learned by the baseline model are unstable due to the small data size (732 images).
- As a result, the model's confidence scores are inaccurate, causing uncertainty queries to select noisy outliers or unrepresentative samples rather than truly "informative" ones.
- By Round 3, the model's latent representation stabilizes. Uncertainty queries begin targeting genuine boundary cases, causing Active Learning to surpass Random Sampling.

### 2. Precision-Recall Trade-offs
Active Learning prioritizes boundary samples where the model struggles. This increases the model's **Recall** ($\approx 33.2\%$ vs $30.9\%$ for Random) by forcing the detector to discover previously omitted objects, although this comes with a slight reduction in Precision due to noisy predictions on hard inputs.

---

## 🚀 Execution & Reproducibility Guide (Hướng dẫn sử dụng)

### 1. Installation (Cài đặt)
Ensure you have Python 3.12+ installed, then clone this repository and install dependencies:
```bash
git clone https://github.com/thien1234ff/TrashDetection.git
cd TrashDetection
pip install -r requirements.txt
```

### 2. Extract Data (Cấu hình dữ liệu)
Download the dataset according to instructions in [data/README.md](file:///c:/Users/acer/Desktop/ComputerVisionContest/data/README.md) and extract it into `Data/Data/GARBAGE CLASSIFICATION/`.

### 3. Run Experiments (Tái hiện thí nghiệm)
Execute the specific scripts to run loops and render comparison charts:
```bash
# Render comparison charts directly from historical metrics:
python experiments/plot_comparison.py

# Re-run Uncertainty active learning loop:
python experiments/run_uncertainty.py

# Re-run Random sampling baseline loop:
python experiments/run_random.py
```

### 4. Start interactive Web UI (Khởi chạy Web UI)
Launch the Streamlit dashboard:
```bash
streamlit run app.py
```
This launches a browser session where you can upload test images, perform text lookup queries, and interact with the performance graphs.
