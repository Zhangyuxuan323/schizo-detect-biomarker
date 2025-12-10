#!/usr/bin/env python3
# fc_mlp_with_shap_lime.py
#
# End-to-end:
#  - Build FC-based MLP classifier on BIDS speech dataset
#  - Plot SHAP global + local explanations
#  - Plot LIME local explanation

import os, json, warnings
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import numpy as np
import pandas as pd
import nibabel as nib

from nilearn.masking import compute_epi_mask
from nilearn.image import clean_img, resample_img, resample_to_img

from bids import BIDSLayout
from sklearn.decomposition import PCA
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix

from scipy.ndimage import gaussian_filter1d

import tensorflow as tf
from tensorflow.keras import layers, models, regularizers

# ====================== USER CONFIG ======================= #
# Data
BIDS_DIR          = Path("/content/ds004302-1.0.1")
TASK              = "speech"
SUBJECTS          = None       # None -> all subjects; or list like ["01","02"]
RUN               = None       # None = first run

# Timing
TR_OVERRIDE       = None
DISCARD_N         = 5
HRF_LAG_SEC       = 4.0
EDGE_TRIM         = 1

# Resampling / smoothing / PCA
VOXEL_ISO         = 4.0
SMOOTH_SIGMA_TR   = 1.0
PCA_K_SPATIAL     = 256        # nodes for FC

# Windowing and labels
WIN               = 12
STRIDE            = 4
MIN_LABEL_FRAC    = 0.60
MAJ_PROP_REQ      = 0.60

CATEGORY_COL_PREFERENCE = ["trial_type","category","stim","stimulus","condition","cond","label"]
INCLUDE_LABELS     = None
EXCLUDE_LABELS     = ["white-noise","white noise","white_noise","noise","silence"]

# Functional connectivity features
USE_FC            = True       # key: use FC features
FC_METRIC         = "corr"
FC_TRI            = "upper"    # use upper-tri without diag -> (256*255/2)=32640 features
FC_EPS            = 1e-6

# Model & training
VAL_SPLIT         = 0.2
EPOCHS            = 80
BATCH_SIZE        = 64
LR                = 1e-3
DROPOUT           = 0.4
L2                = 1e-4
EARLY_STOP_PATIENCE = 10
CLASS_BALANCE     = True
LABEL_SMOOTH_EPS  = 0.1

SUBJECT_WISE_CV   = False      # keep False for SHAP/LIME demo
CV_FOLDS          = 5

OUT_DIR           = Path("outputs_speech_fc")
SEED              = 42
# ========================================================= #

np.random.seed(SEED)
tf.random.set_seed(SEED)
warnings.filterwarnings("ignore", category=FutureWarning)
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------ IO & events ------------------------ #
def list_subjects(layout: BIDSLayout, subjects_cfg) -> List[str]:
    subs = sorted(layout.get_subjects())
    if subjects_cfg is None:
        return subs
    if isinstance(subjects_cfg, (list, tuple)):
        want = [str(s).zfill(2) for s in subjects_cfg]
        return [s for s in subs if s in want]
    return subs

def pick_run(layout, subject, task, run=None) -> Path:
    runs = layout.get(subject=subject, task=task, suffix="bold",
                      extension=[".nii.gz",".nii"])
    if run is not None:
        runs = [r for r in runs if str(r.entities.get("run","")).zfill(2) == str(run).zfill(2)]
    if not runs:
        raise RuntimeError(f"No BOLD found for sub-{subject}, task-{task}, run={run}")
    return Path(runs[0].path)

def guess_events_path(bold_path: Path, task: str) -> Optional[Path]:
    base = str(bold_path).replace("_bold.nii.gz", "").replace("_bold.nii", "")
    for ext in (".tsv",".tsv.gz"):
        p = Path(base + "_events" + ext)
        if p.exists():
            return p
    root = bold_path.parents[2] if "func" in str(bold_path) else bold_path.parents[1]
    for ext in (".tsv",".tsv.gz"):
        cand = root / f"task-{task}_events{ext}"
        if cand.exists():
            return cand
    return None

def load_events(p: Path) -> pd.DataFrame:
    df = pd.read_csv(p, sep="\t", compression="gzip" if p.suffix==".gz" else None)
    if "onset" not in df.columns:
        raise RuntimeError(f"events missing 'onset': {p}")
    if "duration" not in df.columns:
        df["duration"] = 0.0
    return df

def choose_label_column(df: pd.DataFrame) -> Optional[str]:
    for c in CATEGORY_COL_PREFERENCE:
        if c in df.columns and df[c].dropna().size > 0:
            return c
    for c in df.columns:
        if c in ("onset","duration"):
            continue
        if df[c].dropna().astype(str).nunique() > 0:
            return c
    return None

def filter_labels(df: pd.DataFrame, label_col: str, include, exclude) -> pd.DataFrame:
    dff = df.copy()
    dff[label_col] = dff[label_col].astype(str)
    low = dff[label_col].str.lower().str.replace("-","").str.replace("_","").str.strip()

    def norm_list(lst):
        return [str(x).lower().replace("-","").replace("_","").strip() for x in lst] if lst else None

    inc = norm_list(include)
    exc = norm_list(exclude)
    if inc is not None:
        dff = dff[low.isin(inc)]
        low = dff[label_col].str.lower().str.replace("-","").str.replace("_","").str.strip()
    if exc:
        dff = dff[~low.isin(exc)]
    return dff

# --------------------- labeling & windows --------------------- #
def build_label_vector(df: pd.DataFrame, n_tp: int, tr: float, label_col: str,
                       hrf_lag_sec=0.0, edge_trim=0):
    classes = sorted(df[label_col].dropna().astype(str).unique().tolist())
    lab2id = {lab:i for i,lab in enumerate(classes)}
    y = -1 * np.ones(n_tp, dtype=int)
    lag_trs = int(round(hrf_lag_sec / tr))

    for _, row in df.iterrows():
        lab = str(row[label_col])
        onset = float(row["onset"])
        dur = float(row["duration"]) if not pd.isna(row["duration"]) else 0.0
        start = max(0, int(np.floor(onset/tr)) + lag_trs)
        end = n_tp if dur <= 0 else min(n_tp, int(np.ceil((onset+dur)/tr)) + lag_trs)
        if edge_trim > 0:
            start += edge_trim
            end   -= edge_trim
        if start < end and lab in lab2id:
            y[start:end] = lab2id[lab]

    class_names = [lab for lab,_ in sorted(lab2id.items(), key=lambda kv: kv[1])]
    return y, class_names

def make_windows(X: np.ndarray, y: np.ndarray, win:int, stride:int,
                 min_label_frac:float, maj_prop_req:float):
    idxs, Xw, yw = [], [], []
    for s in range(0, len(y) - win + 1, stride):
        sl = slice(s, s + win)
        lab = y[sl]
        mask = lab >= 0
        if not mask.any():
            continue
        if mask.mean() < min_label_frac:
            continue
        vals, cnt = np.unique(lab[mask], return_counts=True)
        k = vals[cnt.argmax()]
        if cnt.max() / mask.sum() < maj_prop_req:
            continue
        Xw.append(X[sl])
        yw.append(k)
        idxs.append((s, s + win))
    if not Xw:
        return None, None, []
    return np.stack(Xw), np.array(yw), idxs

def balance_downsample(Xw, yw, seed=SEED):
    if not CLASS_BALANCE:
        return Xw, yw
    classes, counts = np.unique(yw, return_counts=True)
    m = counts.min()
    rng = np.random.default_rng(seed)
    keep = []
    for c in classes:
        idx = np.where(yw == c)[0]
        if len(idx) > m:
            idx = rng.choice(idx, size=m, replace=False)
        keep.append(idx)
    keep = np.concatenate(keep)
    rng.shuffle(keep)
    return Xw[keep], yw[keep]

# --------- FC feature extraction --------- #
def windows_to_fc_features(Xw: np.ndarray,
                           metric: str = "corr",
                           tri: str = "upper",
                           eps: float = 1e-6) -> np.ndarray:
    """
    Xw: (N_windows, T, V)
    Returns: (N_windows, n_features) FC vectors.
    """
    N, T, V = Xw.shape
    if metric != "corr":
        raise ValueError("Only Pearson correlation supported for now.")
    if tri == "upper":
        iu = np.triu_indices(V, k=1)
        n_feats = len(iu[0])
    elif tri == "full":
        iu = None
        n_feats = V * V
    else:
        raise ValueError("FC_TRI must be 'upper' or 'full'.")
    feats = np.empty((N, n_feats), dtype=np.float32)

    for i in range(N):
        W = Xw[i]
        W = W - W.mean(axis=0, keepdims=True)
        std = W.std(axis=0, keepdims=True) + eps
        Wn = W / std
        C = (Wn.T @ Wn) / max(T - 1, 1)
        C = np.clip(C, -1.0, 1.0)
        if tri == "upper":
            feats[i] = C[iu]
        else:
            feats[i] = C.reshape(-1)
    return feats

# --------------------- model zoo --------------------- #
def safe_optimizer(lr: float):
    try:
        return tf.keras.optimizers.AdamW(learning_rate=lr, weight_decay=1e-4)
    except Exception:
        return tf.keras.optimizers.Adam(learning_rate=lr)

def smoothed_sparse_ce(num_classes: int, epsilon: float):
    cat_ce = tf.keras.losses.CategoricalCrossentropy(label_smoothing=epsilon)
    def loss_fn(y_true, y_pred):
        y_true = tf.cast(y_true, tf.int32)
        y_true_oh = tf.one_hot(y_true, depth=num_classes)
        return cat_ce(y_true_oh, y_pred)
    return loss_fn

def choose_loss(num_classes: int, epsilon: float):
    if epsilon and epsilon > 0.0:
        return smoothed_sparse_ce(num_classes, epsilon)
    return tf.keras.losses.SparseCategoricalCrossentropy()

def build_mlp(in_dim, n_classes, lr,
              dropout=DROPOUT, l2=L2, label_smooth=LABEL_SMOOTH_EPS):
    m = models.Sequential(name="mlp_fc_features")
    m.add(layers.Input((in_dim,)))
    m.add(layers.Dense(512, activation="relu",
                       kernel_regularizer=regularizers.l2(l2)))
    m.add(layers.Dropout(dropout))
    m.add(layers.Dense(256, activation="relu",
                       kernel_regularizer=regularizers.l2(l2)))
    m.add(layers.Dropout(dropout))
    m.add(layers.Dense(n_classes, activation="softmax"))
    m.compile(optimizer=safe_optimizer(lr),
              loss=choose_loss(n_classes, label_smooth),
              metrics=["accuracy"])
    return m

# ---------------------- subject pipeline ---------------------- #
def process_subject(layout, sub: str):
    run_file = pick_run(layout, sub, TASK, RUN)
    img = nib.load(str(run_file))
    try:
        tr_hdr = float(img.header.get_zooms()[3])
    except Exception:
        tr_hdr = None
    TR = float(TR_OVERRIDE) if TR_OVERRIDE else (tr_hdr if tr_hdr else 2.0)

    mask_img = compute_epi_mask(img)
    cleaned = clean_img(
        img, detrend=True, standardize="zscore_sample",
        t_r=TR, low_pass=None, high_pass=None
    )

    data = cleaned.get_fdata()
    if DISCARD_N and 0 < DISCARD_N < data.shape[-1]:
        data = data[..., DISCARD_N:]
        cleaned = nib.Nifti1Image(data, cleaned.affine, cleaned.header)

    target_aff = np.diag([VOXEL_ISO, VOXEL_ISO, VOXEL_ISO, 1.0])
    img_res  = resample_img(cleaned, target_affine=target_aff, force_resample=True)
    mask_res = resample_to_img(mask_img, img_res,
                               interpolation="nearest", force_resample=True)

    M = mask_res.get_fdata().astype(bool)
    X = img_res.get_fdata()
    X_ts = X[M].T
    Tn, V = X_ts.shape

    if SMOOTH_SIGMA_TR and SMOOTH_SIGMA_TR > 0:
        X_ts = gaussian_filter1d(X_ts, sigma=SMOOTH_SIGMA_TR,
                                 axis=0, mode="nearest")

    if PCA_K_SPATIAL and 0 < PCA_K_SPATIAL < V:
        pca = PCA(n_components=PCA_K_SPATIAL, random_state=SEED)
        X_ts = pca.fit_transform(X_ts)

    ev = guess_events_path(run_file, TASK)
    if ev is None:
        raise RuntimeError(f"No events found for {run_file}")
    df = load_events(ev)
    label_col = choose_label_column(df)
    if label_col is None:
        raise RuntimeError(f"No label column in events for {run_file}")
    df_f = filter_labels(df, label_col, INCLUDE_LABELS, EXCLUDE_LABELS)
    if len(df_f) == 0:
        df_f = df

    y, class_names = build_label_vector(
        df_f, n_tp=X_ts.shape[0], tr=TR,
        label_col=label_col,
        hrf_lag_sec=HRF_LAG_SEC,
        edge_trim=EDGE_TRIM
    )
    return X_ts, y, class_names

def build_dataset_windows(layout, subjects: List[str]):
    all_Xw, all_yw, owner = [], [], []
    class_names_global = None

    for sub in subjects:
        X_ts, y, cls = process_subject(layout, sub)
        if class_names_global is None:
            class_names_global = cls
        else:
            if cls != class_names_global:
                raise RuntimeError(
                    f"Class set differs for subject {sub}: {cls} vs {class_names_global}"
                )
        Xw, yw, _ = make_windows(
            X_ts, y, WIN, STRIDE,
            MIN_LABEL_FRAC, MAJ_PROP_REQ
        )
        if Xw is None:
            continue
        all_Xw.append(Xw)
        all_yw.append(yw)
        owner += [sub] * len(yw)

    if not all_Xw:
        raise RuntimeError("No windows created in dataset.")

    Xw = np.concatenate(all_Xw, axis=0)
    yw = np.concatenate(all_yw, axis=0)
    return Xw, yw, class_names_global, owner

# ------------------------ training / eval ------------------------ #
def compute_class_weights(y: np.ndarray) -> Dict[int,float]:
    classes_present = np.unique(y)
    w = compute_class_weight(class_weight="balanced",
                             classes=classes_present, y=y)
    return {int(c): float(wi) for c,wi in zip(classes_present, w)}

def fit_and_eval(model, train_data, val_data,
                 out_dir: Path, desc: str,
                 class_weight=None,
                 epochs=EPOCHS,
                 batch_size=BATCH_SIZE):
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt  = tf.keras.callbacks.ModelCheckpoint(
        out_dir / "model.keras",
        monitor="val_loss",
        save_best_only=True
    )
    rlrop = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=6,
        min_lr=1e-5
    )
    es    = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=EARLY_STOP_PATIENCE,
        restore_best_weights=True
    )
    history = model.fit(
        *train_data,
        validation_data=val_data,
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weight,
        callbacks=[ckpt, rlrop, es],
        verbose=1
    )

    Xv, yv = val_data
    yhat = np.argmax(model.predict(Xv, verbose=0), axis=1)

    print(f"\n[{desc}] Confusion matrix:\n", confusion_matrix(yv, yhat))
    print(f"\n[{desc}] Report:\n",
          classification_report(yv, yhat))

    return history, yhat

# ------------------ main runner (returns data for XAI) ------------------ #
def run_single_or_multi(layout: BIDSLayout, subjects: List[str]):
    print("Building dataset (windowed)…")
    Xw, yw, class_names, owners = build_dataset_windows(layout, subjects)
    print(f"Classes: {class_names}")
    print(f"Total windows: {len(Xw)} from {len(subjects)} subjects")

    Xw, yw = balance_downsample(Xw, yw)
    print(f"After balance: {len(Xw)} windows | per-class={dict(zip(*np.unique(yw, return_counts=True)))}")

    n = len(Xw)
    idx = np.arange(n)
    rng = np.random.default_rng(SEED)
    rng.shuffle(idx)
    n_val = max(1, int(np.floor(VAL_SPLIT * n)))
    val_idx, tr_idx = idx[:n_val], idx[n_val:]
    Xtr_w, ytr = Xw[tr_idx], yw[tr_idx]
    Xval_w, yval = Xw[val_idx], yw[val_idx]

    if not USE_FC:
        raise RuntimeError("This script is configured for USE_FC=True.")

    print("Using functional connectivity (FC) features per window…")
    Ftr = windows_to_fc_features(Xtr_w, metric=FC_METRIC, tri=FC_TRI, eps=FC_EPS)
    Fval = windows_to_fc_features(Xval_w, metric=FC_METRIC, tri=FC_TRI, eps=FC_EPS)
    print(f"FC feature dim: {Ftr.shape[1]}")

    model = build_mlp(
        in_dim=Ftr.shape[1],
        n_classes=len(class_names),
        lr=LR,
        dropout=DROPOUT,
        l2=L2,
        label_smooth=LABEL_SMOOTH_EPS
    )

    cw = compute_class_weights(ytr)
    hist, yhat = fit_and_eval(
        model,
        (Ftr, ytr),
        (Fval, yval),
        OUT_DIR,
        "FC-MLP",
        class_weight=cw
    )

    # save summary
    report = {
        "mode": "FC-MLP",
        "classes": class_names,
        "n_windows": int(len(Xw)),
        "val_split": VAL_SPLIT,
        "final_val_loss": float(hist.history["val_loss"][-1]),
        "final_val_acc": float(hist.history.get("val_accuracy", [0.0])[-1]),
    }
    with open(OUT_DIR / "report.json", "w") as f:
        json.dump(report, f, indent=2)
    with open(OUT_DIR / "labels.json", "w") as f:
        json.dump({"class_names": class_names}, f, indent=2)

    print(f"\nSaved: {OUT_DIR/'model.keras'}, {OUT_DIR/'labels.json'}, {OUT_DIR/'report.json'}")

    # return objects for SHAP/LIME
    return model, Ftr, ytr, Fval, yval, class_names

def run():
    print("Building BIDS layout…")
    layout = BIDSLayout(BIDS_DIR, validate=False)
    subjects = list_subjects(layout, SUBJECTS)
    if not subjects:
        raise RuntimeError("No subjects found in dataset")
    print(f"Using {len(subjects)} subject(s): "
          f"{subjects if len(subjects)<=10 else subjects[:10]+['…']}")

    if SUBJECT_WISE_CV and len(subjects) >= CV_FOLDS:
        raise RuntimeError("For SHAP/LIME demo, set SUBJECT_WISE_CV=False.")
    return run_single_or_multi(layout, subjects)

# ====================== RUN & EXPLAIN ======================= #
if __name__ == "__main__":
    model, Ftr, ytr, Fval, yval, class_names = run()

    # ---------- Install SHAP & LIME (if not already) ----------
    try:
        import shap
    except ImportError:
        import subprocess, sys
        subprocess.check_call([sys.executable, "-m", "pip", "install", "shap"])
        import shap

    try:
        from lime.lime_tabular import LimeTabularExplainer
    except ImportError:
        import subprocess, sys
        subprocess.check_call([sys.executable, "-m", "pip", "install", "lime"])
        from lime.lime_tabular import LimeTabularExplainer

    # ---------- SHAP: Global + Local ----------
    # Based on SHAP tabular examples and docs for neural networks. :contentReference[oaicite:0]{index=0}
    print("\n=== SHAP explanations ===")
    # use a subset of training data as background for efficiency
    bg_size = min(200, Ftr.shape[0])
    background = Ftr[np.random.choice(Ftr.shape[0], bg_size, replace=False)]

    # For Keras tabular models, shap.Explainer with a background works well.
    # Set check_additivity=False for high-dimensional data as recommended by SHAP docs
    explainer = shap.Explainer(model, background, check_additivity=False)

    # subset of validation data to explain
    n_explain = min(200, Fval.shape[0])
    X_explain = Fval[:n_explain]

    # Increase max_evals to avoid the ValueError for permutation explainer
    shap_values = explainer(X_explain, max_evals=65536) # Use a value >= 2*num_features + 1

    # Global importance: which FC edges matter overall
    shap.plots.beeswarm(shap_values, max_display=20)

    # Bar plot (optional): mean |SHAP|
    shap.plots.bar(shap_values, max_display=20)

    # Local explanation for first validation sample
    shap.plots.waterfall(shap_values[0], max_display=20)

    # ---------- LIME: Local explanation ----------
    # LIME for tabular models. :contentReference[oaicite:1]{index=1}
    print("\n=== LIME explanation for one sample ===")
    explainer_lime = LimeTabularExplainer(
        training_data=Ftr,
        feature_names=[f"edge_{i}" for i in range(Ftr.shape[1])],
        class_names=class_names,
        mode='classification',
        discretize_continuous=False
    )

    # choose one validation instance
    i = 0
    x = Fval[i]

    lime_exp = explainer_lime.explain_instance(
        data_row=x,
        predict_fn=lambda x_batch: model.predict(x_batch, verbose=0),
        num_features=20,
        top_labels=1
    )

    # print textual explanation for top class
    top_label = lime_exp.top_labels[0]
    print(f"\nLIME top features for sample {i}, predicted class '{class_names[top_label]}':")
    for feat, weight in lime_exp.as_list(label=top_label):
        print(f"{feat}: {weight}")

    # In notebook environments you can also do:
    # lime_exp.show_in_notebook(show_table=True)
