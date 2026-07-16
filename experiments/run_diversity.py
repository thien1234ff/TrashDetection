import os
import json
import random
import time
import torch
from pathlib import Path
from ultralytics import YOLO

# Import modules from src
from src.preprocessor import get_default_dataset_paths, build_subset, write_data_yaml
from src.sampler import select_diverse_samples
from src.train import train_and_val_project
from src.evaluation import append_history

def main():
    # ---- 1) Setup Directories and Paths ----
    workspace_root = Path(r"c:\Users\acer\Desktop\ComputerVisionContest")
    save_root = workspace_root / "runs/active_learning"
    div_dir = save_root / "diversity"
    div_dir.mkdir(parents=True, exist_ok=True)
    
    state_path = div_dir / "al_state_diversity.json"
    hist_path = div_dir / "al_history_diversity.csv"
    
    # Get dataset paths
    dataset_root, train_img_dir, train_lbl_dir, val_img_dir = get_default_dataset_paths()
    print(f"Dataset root: {dataset_root}")
    
    # Hyperparameters
    K_PER_ROUND = 200
    TARGET_ROUND = 3
    EPOCHS_FT = 15
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Get all training images
    all_imgs = sorted([p.name for p in train_img_dir.glob("*.jpg")])
    if not all_imgs:
        raise FileNotFoundError(f"No image files found in {train_img_dir}")
        
    print(f"Total available train images: {len(all_imgs)}")
    
    # ---- 2) Initialize/Load State ----
    if state_path.exists():
        with open(state_path, "r", encoding="utf-8") as f:
            state = json.load(f)
        print(f"Loaded diversity state. Current round: {state['round']}")
    else:
        # Partition baseline
        labeled_names = all_imgs[:732]
        pool_names = all_imgs[732:]
        state = {
            "round": 0,
            "labeled_names": labeled_names,
            "pool_names": pool_names,
            "best_by_round": {}
        }
        print("Initialized diversity baseline state.")

    # ---- 3) Round 0 Baseline (Shared with AL) ----
    round0_dir = div_dir / "round_0"
    round0_dir.mkdir(parents=True, exist_ok=True)
    
    # Retrieve Round 0 weights from Uncertainty run or fallback to Model/round0
    local_baseline_pt = workspace_root / "Model/round0/best (1).pt"
    if not local_baseline_pt.exists():
        local_baseline_pt = workspace_root / "Model/round0/best.pt"
    
    unc_baseline = save_root / "uncertainty/round_0/weights/best.pt"
    if unc_baseline.exists():
        baseline_pt = unc_baseline
    else:
        baseline_pt = local_baseline_pt
        
    if str(0) not in state["best_by_round"]:
        if baseline_pt.exists():
            print(f"Using baseline checkpoint: {baseline_pt}")
            state["best_by_round"]["0"] = str(baseline_pt.resolve())
            
            # Record Round 0 history by validation if hist_path doesn't exist
            if not hist_path.exists():
                print("Evaluating baseline on validation set...")
                build_subset(round0_dir, state["labeled_names"], train_img_dir, train_lbl_dir)
                yaml_path = write_data_yaml(round0_dir, val_img_dir)
                model = YOLO(str(baseline_pt))
                metrics = model.val(data=str(yaml_path), split="val", imgsz=640, conf=0.001, iou=0.7, device=DEVICE, verbose=False)
                
                row0 = {
                    "round": 0,
                    "labeled": len(state["labeled_names"]),
                    "k_selected": 0,
                    "strategy": "diversity",
                    "map50": float(metrics.box.map50),
                    "map50_95": float(metrics.box.map),
                    "precision": float(metrics.box.mp),
                    "recall": float(metrics.box.mr),
                    "save_dir": str(baseline_pt.parent),
                    "best_weight": str(baseline_pt),
                }
                append_history(hist_path, row0)
        else:
            raise FileNotFoundError("❌ Please run Uncertainty active learning Round 0 first or ensure Model/round0 weights exist.")
            
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)

    # ---- 4) Diversity Active Learning Loops (Rounds 1 -> 3) ----
    start_round = state["round"] + 1
    
    for r in range(start_round, TARGET_ROUND + 1):
        print(f"\n================= DIVERSITY ROUND {r} =================")
        prev_best = Path(state["best_by_round"][str(r-1)])
        
        labeled = state["labeled_names"]
        pool = state["pool_names"]
        
        if len(pool) < K_PER_ROUND:
            print(f"Pool size {len(pool)} is too small for selecting K={K_PER_ROUND}")
            break
            
        # 1) Select diverse samples using features from the model
        print(f"Extracting features and selecting diverse samples...")
        scorer = YOLO(str(prev_best))
        selected_names = select_diverse_samples(
            model=scorer,
            pool_names=pool,
            train_img_dir=train_img_dir,
            k=K_PER_ROUND,
            nc=6,
            seed=300 + r,
            device=DEVICE
        )
        
        # 2) Update lists
        selected_set = set(selected_names)
        labeled_new = labeled + selected_names
        pool_new = [n for n in pool if n not in selected_set]
        
        # 3) Build directory
        subset_dir = div_dir / f"subset_round_{r}"
        build_subset(subset_dir, labeled_new, train_img_dir, train_lbl_dir)
        yaml_path = write_data_yaml(subset_dir, val_img_dir)
        
        # 4) Train
        run_dir_name = f"round_{r}"
        print(f"Huấn luyện round {r} diversity-based active learning trên {len(labeled_new)} mẫu...")
        
        metrics, best_pt, real_run = train_and_val_project(
            weights_in=str(prev_best),
            data_yaml=yaml_path,
            run_name=run_dir_name,
            project_name="AL_YOLOv8_diversity",
            epochs=EPOCHS_FT,
            imgsz=640,
            batch=16,
            device=DEVICE,
            custom_save_root=save_root
        )
            
        # 5) Log metrics
        row = {
            "round": r,
            "labeled": len(labeled_new),
            "k_selected": len(selected_names),
            "strategy": "diversity",
            "map50": float(metrics.box.map50),
            "map50_95": float(metrics.box.map),
            "precision": float(metrics.box.mp),
            "recall": float(metrics.box.mr),
            "save_dir": str(real_run),
            "best_weight": str(best_pt),
        }
        append_history(hist_path, row)
        
        # 6) Update state
        state["round"] = r
        state["labeled_names"] = labeled_new
        state["pool_names"] = pool_new
        state["best_by_round"][str(r)] = str(best_pt.resolve())
        
        with open(state_path, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2)
            
        print(f"✅ DIVERSITY ROUND {r} DONE | mAP50-95 = {row['map50_95']:.4f}")

if __name__ == "__main__":
    main()
