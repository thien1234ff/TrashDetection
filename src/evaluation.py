import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List

def append_history(csv_path: Path, row: Dict) -> None:
    """
    Appends a new round's metrics row to a history log file.
    """
    df = pd.read_csv(csv_path) if csv_path.exists() else pd.DataFrame()
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(csv_path, index=False)

def plot_active_learning_comparison(
    hist_paths: Dict[str, Path], 
    save_dir: Path = None
) -> None:
    """
    Loads active learning histories and plots metrics side-by-side.
    
    Args:
        hist_paths: Dict mapping strategy name (e.g., "Uncertainty", "Random", "Diversity") to Path of csv
        save_dir: Folder to save generated charts to.
    """
    dfs = {}
    for name, path in hist_paths.items():
        if path.exists():
            dfs[name] = pd.read_csv(path).sort_values("round")
        else:
            print(f"⚠️ Warning: History log file not found for {name} at {path}")
            
    if not dfs:
        print("❌ No history files found to plot.")
        return
        
    metrics = [
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("map50", "mAP@0.5"),
        ("map50_95", "mAP@0.5:0.95"),
    ]
    
    # 1) Generate plot of each metric over Rounds
    for col, title in metrics:
        plt.figure(figsize=(8, 5))
        for name, df in dfs.items():
            marker = "o" if "Uncertainty" in name else "s" if "Random" in name else "^"
            linestyle = "-" if "Random" not in name else "--"
            plt.plot(df["round"], df[col], marker=marker, linestyle=linestyle, label=name)
            
        plt.xlabel("Round")
        plt.ylabel(title)
        plt.title(f"So sánh {title} qua các vòng gán nhãn")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.legend()
        
        if save_dir:
            save_dir.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_dir / f"comparison_{col}.png", dpi=300, bbox_inches="tight")
            plt.close()
        else:
            plt.show()

    # 2) Generate combined plot showing performance vs Number of Labeled Samples (Label Efficiency)
    plt.figure(figsize=(9, 6))
    for name, df in dfs.items():
        if "labeled" in df.columns:
            marker = "o" if "Uncertainty" in name else "s" if "Random" in name else "^"
            linestyle = "-" if "Random" not in name else "--"
            plt.plot(df["labeled"], df["map50_95"], marker=marker, linestyle=linestyle, label=f"{name}")
            
    plt.xlabel("# Ảnh đã gán nhãn (Labeled budget)")
    plt.ylabel("mAP50-95")
    plt.title("Đường cong hiệu quả nhãn (Label-Efficiency Curves)")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    
    if save_dir:
        plt.savefig(save_dir / "label_efficiency_map.png", dpi=300, bbox_inches="tight")
        plt.close()
    else:
        plt.show()
