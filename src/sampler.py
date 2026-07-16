import gc
import random
import numpy as np
import torch
from typing import List
from pathlib import Path
from ultralytics import YOLO

# ---- 1) Uncertainty Sampling ----

def uncertainty_scores(
    model: YOLO, 
    img_paths: List[Path], 
    conf: float = 0.01, 
    iou: float = 0.7,
    imgsz: int = 320, 
    chunk: int = 8, 
    device: str = "cpu"
) -> List[float]:
    """
    Computes image-level uncertainty scores using predictions from the YOLO model.
    Score = mean(1.0 - confidence) for boxes. Score is 1.0 if no boxes are detected.
    """
    scores = []
    for i in range(0, len(img_paths), chunk):
        batch = img_paths[i:i+chunk]
        results = model.predict(
            source=[str(p) for p in batch],
            conf=conf, iou=iou, imgsz=imgsz,
            device=device, stream=True, verbose=False
        )
        for r in results:
            if not getattr(r, "boxes", None) or len(r.boxes) == 0:
                scores.append(1.0)
            else:
                c = r.boxes.conf.detach().cpu().numpy()
                scores.append(float(np.mean(1.0 - c)))
                
        # Clear CUDA cache if GPU is used
        if str(device) != "cpu":
            torch.cuda.empty_cache()
        gc.collect()
        
    return scores

def select_uncertain_samples(
    model: YOLO,
    pool_names: List[str],
    train_img_dir: Path,
    k: int,
    pool_eval_cap: int = 1500,
    seed: int = 42,
    device: str = "cpu"
) -> List[str]:
    """
    Evaluates a capped pool of candidates and returns the top-K most uncertain sample filenames.
    """
    random.seed(seed)
    # Capping evaluation for scalability
    if len(pool_names) <= pool_eval_cap:
        pool_eval_names = pool_names
    else:
        pool_eval_names = random.sample(pool_names, pool_eval_cap)
        
    pool_eval_paths = [train_img_dir / name for name in pool_eval_names]
    
    scores = uncertainty_scores(
        model=model,
        img_paths=pool_eval_paths,
        device=device
    )
    
    top_idx = np.argsort(scores)[::-1][:k]
    selected_names = [pool_eval_names[idx] for idx in top_idx]
    return selected_names


# ---- 2) Diversity Sampling (K-Center Greedy) ----

def pred_hist_features(
    model: YOLO, 
    img_paths: List[Path], 
    nc: int = 6,
    conf: float = 0.01, 
    iou: float = 0.7, 
    imgsz: int = 320,
    chunk: int = 8, 
    device: str = "cpu"
) -> np.ndarray:
    """
    Predicts classes and computes confidence histograms + prediction count stats as features.
    Returns:
        np.ndarray of shape (len(img_paths), nc + 3)
    """
    feats = []
    for i in range(0, len(img_paths), chunk):
        batch = img_paths[i:i+chunk]
        results = model.predict(
            source=[str(p) for p in batch],
            conf=conf, iou=iou, imgsz=imgsz,
            device=device, stream=True, verbose=False
        )
        for r in results:
            v = np.zeros(nc + 3, dtype=np.float32)  # [sum_conf_per_class]*nc + num_boxes + mean_conf + empty_flag
            if not getattr(r, "boxes", None) or len(r.boxes) == 0:
                v[-1] = 1.0
            else:
                cls = r.boxes.cls.detach().cpu().numpy().astype(int)
                confs = r.boxes.conf.detach().cpu().numpy().astype(np.float32)
                for c, sc in zip(cls, confs):
                    if 0 <= c < nc:
                        v[c] += sc
                v[nc] = float(len(confs))
                v[nc+1] = float(np.mean(confs))
                v[nc+2] = 0.0
            feats.append(v)
            
        if str(device) != "cpu":
            torch.cuda.empty_cache()
        gc.collect()
        
    return np.stack(feats, axis=0)

def l2_normalize(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Performs Row-wise L2 normalization."""
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n = np.maximum(n, eps)
    return X / n

def kcenter_greedy(X: np.ndarray, k: int, seed: int = 42) -> List[int]:
    """
    K-Center Greedy heuristic algorithm to pick diverse centroids.
    """
    n = X.shape[0]
    if n == 0:
        return []
    k = min(k, n)
    Xn = l2_normalize(X)

    rng = np.random.default_rng(seed)
    first = int(rng.integers(0, n))
    centers = [first]

    sim = Xn @ Xn[first].reshape(-1, 1)
    min_dist = 1.0 - sim.squeeze(1)

    for _ in range(1, k):
        idx = int(np.argmax(min_dist))
        centers.append(idx)
        sim = Xn @ Xn[idx].reshape(-1, 1)
        dist = 1.0 - sim.squeeze(1)
        min_dist = np.minimum(min_dist, dist)

    return centers

def select_diverse_samples(
    model: YOLO,
    pool_names: List[str],
    train_img_dir: Path,
    k: int,
    nc: int = 6,
    pool_eval_cap: int = 1500,
    seed: int = 42,
    device: str = "cpu"
) -> List[str]:
    """
    Selects K diverse sample filenames using representation features and K-Center Greedy.
    """
    random.seed(seed)
    if len(pool_names) <= pool_eval_cap:
        pool_eval_names = pool_names
    else:
        pool_eval_names = random.sample(pool_names, pool_eval_cap)
        
    pool_eval_paths = [train_img_dir / name for name in pool_eval_names]
    
    X = pred_hist_features(
        model=model,
        img_paths=pool_eval_paths,
        nc=nc,
        device=device
    )
    
    idxs = kcenter_greedy(X, k=k, seed=seed)
    selected_names = [pool_eval_names[i] for i in idxs]
    return selected_names


# ---- 3) Random Sampling (Baseline Control) ----

def select_random_samples(
    pool_names: List[str],
    k: int,
    seed: int = 42
) -> List[str]:
    """
    Randomly selects K sample filenames from the pool.
    """
    random.seed(seed)
    return random.sample(pool_names, k)
