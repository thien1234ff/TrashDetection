import os
import shutil
import yaml
from pathlib import Path
from typing import List, Tuple

# ---- Default Configuration ----
NAMES = ['BIODEGRADABLE', 'CARDBOARD', 'GLASS', 'METAL', 'PAPER', 'PLASTIC']
NC = len(NAMES)

def get_default_dataset_paths() -> Tuple[Path, Path, Path, Path]:
    """
    Attempts to locate the garbage classification dataset in the workspace.
    Returns:
        Tuple of (dataset_root, train_img_dir, train_lbl_dir, val_img_dir)
    """
    workspace_root = Path(r"c:\Users\acer\Desktop\ComputerVisionContest")
    
    candidates = [
        workspace_root / "Data/Data/GARBAGE CLASSIFICATION",
        workspace_root / "Data/GARBAGE CLASSIFICATION",
        Path("./Data/Data/GARBAGE CLASSIFICATION"),
        Path("./Data/GARBAGE CLASSIFICATION"),
    ]
    
    dataset_root = candidates[0]
    for path in candidates:
        if path.exists() and (path / "train/images").exists():
            dataset_root = path.resolve()
            break
            
    train_img_dir = dataset_root / "train/images"
    train_lbl_dir = dataset_root / "train/labels"
    val_img_dir = dataset_root / "valid/images"
    
    return dataset_root, train_img_dir, train_lbl_dir, val_img_dir

def label_path_from_imgname(img_name: str, lbl_dir: Path) -> Path:
    """Gets corresponding txt label file path from image filename."""
    return lbl_dir / (Path(img_name).stem + ".txt")

def build_subset(
    round_dir: Path, 
    labeled_names: List[str], 
    train_img_dir: Path = None, 
    train_lbl_dir: Path = None
) -> None:
    """
    Copies images and their corresponding YOLO label txt files to the round subset directory.
    """
    if train_img_dir is None or train_lbl_dir is None:
        _, def_train_img, def_train_lbl, _ = get_default_dataset_paths()
        train_img_dir = train_img_dir or def_train_img
        train_lbl_dir = train_lbl_dir or def_train_lbl

    img_out = round_dir / "images/train"
    lbl_out = round_dir / "labels/train"
    
    # Clean output folders if they already exist to prevent cross-contamination
    if img_out.exists():
        shutil.rmtree(img_out)
    if lbl_out.exists():
        shutil.rmtree(lbl_out)
        
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)
    
    for fname in labeled_names:
        src_img = train_img_dir / fname
        src_lbl = label_path_from_imgname(fname, train_lbl_dir)
        
        if src_img.exists():
            shutil.copy2(src_img, img_out / fname)
        if src_lbl.exists():
            shutil.copy2(src_lbl, lbl_out / (Path(fname).stem + ".txt"))

def write_data_yaml(round_dir: Path, val_img_dir: Path = None) -> Path:
    """
    Writes data.yaml config for YOLOv8 model training.
    """
    if val_img_dir is None:
        _, _, _, val_img_dir = get_default_dataset_paths()

    data = {
        "train": str((round_dir / "images/train").resolve()),
        "val": str(val_img_dir.resolve()),
        "nc": NC,
        "names": NAMES
    }
    p = round_dir / "data.yaml"
    p.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return p
