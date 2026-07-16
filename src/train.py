import os
from pathlib import Path
from typing import Tuple, List
from ultralytics import YOLO

# Disable wandb logging to keep execution offline and speed up training
os.environ["WANDB_DISABLED"] = "true"
os.environ["WANDB_MODE"] = "disabled"

def find_best_pt(project_name: str, run_name: str, custom_save_root: Path = None) -> Path:
    """
    Looks for the best.pt weights in standard locations.
    """
    save_root = custom_save_root or Path("/content/AL_YOLOv8_runs")
    
    candidates = [
        Path("runs/detect") / project_name / run_name / "weights/best.pt",
        Path(project_name) / run_name / "weights/best.pt",
        save_root / project_name / run_name / "weights/best.pt",
        Path("Model") / run_name / "best.pt",
        Path("Model") / run_name / "best (1).pt"
    ]
    
    for p in candidates:
        if p.exists():
            return p.resolve()
            
    return None

def train_and_val_project(
    weights_in: str,
    data_yaml: Path,
    run_name: str,
    project_name: str,
    epochs: int = 15,
    imgsz: int = 640,
    batch: int = 16,
    device: str = "cpu",
    custom_save_root: Path = None
) -> Tuple[object, Path, Path]:
    """
    Huấn luyện (Fine-tune) mô hình YOLOv8 trên tập dữ liệu và chạy đánh giá (validation).
    
    Args:
        weights_in: Đường dẫn file weights (.pt) khởi đầu
        data_yaml: Đường dẫn cấu hình data.yaml
        run_name: Tên của lượt chạy (vd: round_1)
        project_name: Tên project chứa lượt chạy
        epochs: Số epochs huấn luyện
        imgsz: Kích thước ảnh đầu vào
        batch: Batch size
        device: Cấu hình phần cứng (cuda/cpu)
        custom_save_root: Thư mục gốc lưu trữ lượt chạy
        
    Returns:
        metrics: Kết quả val (mAP, Precision, Recall...)
        best_pt: Đường dẫn file weights tốt nhất sau khi train
        real_run: Thư mục chạy thực tế
    """
    model = YOLO(str(weights_in))
    
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=project_name,
        name=run_name,
        exist_ok=True,
        verbose=False
    )
    
    save_root = custom_save_root or Path("/content/AL_YOLOv8_runs")
    
    # Locate best.pt output weight file
    candidates = [
        Path("runs/detect") / project_name / run_name / "weights/best.pt",
        Path(project_name) / run_name / "weights/best.pt",
        save_root / project_name / run_name / "weights/best.pt",
        Path("Model") / run_name / "best.pt"
    ]
    
    best_pt = next((p for p in candidates if p.exists()), None)
    if not best_pt:
        raise FileNotFoundError(
            f"❌ Không tìm thấy best.pt trong các đường dẫn sau:\n" + "\n".join(str(p) for p in candidates)
        )
        
    real_run = best_pt.parent.parent
    print(f"✅ Đã tìm thấy best.pt tại: {best_pt}")
    
    # Run evaluation
    metrics = model.val(
        data=str(data_yaml),
        split="val",
        imgsz=imgsz,
        conf=0.001,
        iou=0.7,
        device=device,
        verbose=False
    )
    
    return metrics, best_pt, real_run
