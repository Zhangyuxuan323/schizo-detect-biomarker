name: speech-bids-end2end-explain
description: >
  End-to-end BIDS fMRI pipeline for the OpenNeuro ds004302 speech task (or compatible
  BIDS datasets), with gradient-based explainability (Saliency & Integrated Gradients)
  and export of voxelwise attribution maps and top feature tables.

readme: |
  # Speech BIDS End-to-End fMRI Classification + Explainability

  This repository provides a single, notebook-friendly Python script for training and explaining
  an end-to-end fMRI classifier on a BIDS dataset, using the **OpenNeuro ds004302 (speech)**
  dataset as the default example.

  The pipeline:

  - Converts raw 4D BOLD data into labeled temporal windows.
  - Trains neural sequence models (MLP / 1D-CNN / LSTM / CNN-LSTM).
  - Computes gradient-based attribution maps using:
    - **Saliency (vanilla gradients)**
    - **Integrated Gradients (IG)**
  - Exports:
    - CSVs of top features (per class + global).
    - Group-level voxelwise attribution NIfTI maps (per class).

  It is designed to be:

  - **End-to-end**: from BIDS → preprocessing → windowing → training → explanations.
  - **Configurable**: via a single `USER CONFIG` block at the top of the script.
  - **Re-usable**: can be pointed at other compatible BIDS datasets with minimal edits.

  ---

  ## 1. Script Overview

  **Script:** `speech_bids_end2end_notebook_explain.py`

  **Main stages:**

  1. Build a BIDS layout using `pybids.BIDSLayout`.
  2. For each subject:
     - Load the specified `task-speech` BOLD run.
     - Preprocess and mask the 4D BOLD image.
     - Optionally compress spatial information with PCA.
     - Align BOLD time series with events.
     - Slice into fixed-length labeled temporal windows.
  3. Concatenate windows across subjects into a single dataset.
  4. Train a neural model (MLP / CNN / LSTM / CNN-LSTM).
  5. Run **Saliency** and/or **Integrated Gradients** on validation windows.
  6. Aggregate attributions:
     - Per-feature (PCA component or voxel).
     - Per-class and global.
  7. Project attributions back into voxel space and export:
     - Per-class group NIfTI maps.
     - CSVs of top-ranked features.

  The task is framed as **multi-class classification** using labels derived from BIDS
  `*_events.tsv` files.

  ---

  ## 2. Dataset & BIDS Requirements

  ### Default dataset

  - **Dataset:** OpenNeuro `ds004302` (v1.0.1 or later)
  - **Task:** `task-speech`
  - **Paradigm:** Auditory speech perception with multiple stimulus conditions
    (e.g. words, sentences, reversed speech, noise).

  ### Expected BIDS structure

  The script assumes a standard BIDS layout, including:

  - Functional runs:
    - `sub-*/func/sub-*_task-speech_bold.nii[.gz]`
  - Events:
    - `sub-*/func/sub-*_task-speech_events.tsv`

  A label column is chosen automatically from:

  ```text
  ["trial_type", "category", "stim", "stimulus", "condition", "cond", "label"]
  ```

  You can adapt to other BIDS datasets by changing:

  - `BIDS_DIR`
  - `TASK`
  - `RUN`
  - `CATEGORY_COL_PREFERENCE`
  - `INCLUDE_LABELS`
  - `EXCLUDE_LABELS`

  ---

  ## 3. Preprocessing Pipeline

  Implemented with **NiBabel**, **Nilearn**, and **NumPy**.

  For each subject:

  1. **Load BOLD**
     - Selected via `BIDSLayout`.
     - Loaded with `nibabel.load`.
     - TR read from header unless `TR_OVERRIDE` is set.

  2. **Brain Mask**
     - Estimated from the BOLD image with
       `nilearn.masking.compute_epi_mask`.

  3. **Temporal Cleaning**
     - `nilearn.image.clean_img` with:
       - `detrend=True`
       - `standardize="zscore_sample"`
     - First `DISCARD_N` volumes are dropped to remove non–steady-state effects.

  4. **Spatial Resampling & Masking**
     - Resample to isotropic voxels (`VOXEL_ISO`, default 4 mm) via `resample_img`.
     - Resample mask to the functional grid via `resample_to_img`.
     - Extract masked voxels to form a 2D time series:
       - `X_ts` with shape `(T, V)` = (timepoints, features).

  5. **Temporal Smoothing (optional)**
     - Apply Gaussian smoothing across time:
       - `scipy.ndimage.gaussian_filter1d` with `SMOOTH_SIGMA_TR` (in TRs).

  6. **Spatial PCA (optional)**
     - If `PCA_K_SPATIAL > 0`, apply PCA to reduce `V → PCA_K_SPATIAL`.
     - PCA model is stored in `META_BY_SUB` for later back-projection of attributions.

  **Outputs per subject:**

  - Cleaned feature matrix `X_ts` of shape `(T, V_feat)`.
  - Label vector `y` of length `T`.
  - Metadata needed for explanation back-projection.

  ---

  ## 4. Label Construction & Windowing

  ### Label vector

  For each subject:

  1. Load `*_events.tsv`.
  2. Choose a label column from `CATEGORY_COL_PREFERENCE`.
  3. Apply:
     - `INCLUDE_LABELS` (keep only specified labels, if set).
     - `EXCLUDE_LABELS` (remove unwanted conditions such as noise/silence).
  4. Build a discrete label vector `y`:
     - One entry per TR (after preprocessing).
     - Values are integer class IDs; `-1` = unlabeled.
     - `HRF_LAG_SEC` shifts labels forward to approximate the hemodynamic lag.
     - `EDGE_TRIM` trims event edges to reduce ambiguity.

  ### Sliding windowing

  Convert continuous time series into supervised samples:

  - Hyperparameters:
    - `WIN`: window length (in TRs).
    - `STRIDE`: step size (in TRs).
    - `MIN_LABEL_FRAC`: minimum fraction of labeled TRs in a window.
    - `MAJ_PROP_REQ`: minimum fraction of labeled TRs that must agree on the majority class.

  For each candidate window:

  - Reject if:
    - Too many unlabeled TRs.
    - No clear label majority.
  - Otherwise:
    - Store window with shape `(WIN, V_feat)`.
    - Assign the majority class as its label.

  All accepted windows across subjects are concatenated into:

  - `Xw`: shape `(N_windows, WIN, V_feat)`
  - `yw`: shape `(N_windows,)`
  - Subject ownership metadata.

  If `CLASS_BALANCE = True`, the script downsamples to equalize class counts.

  ---

  ## 5. Model Zoo

  You can choose the model via `MODE` in the `USER CONFIG` block:

  1. **MLP (`MODE="mlp"`)**
     - Uses window-level mean and std:
       - `windows_to_features_meanstd(Xw)` → `(N, 2 * V_feat)`
     - Architecture:
       - Dense(512, ReLU, L2) → Dropout
       - Dense(256, ReLU, L2) → Dropout
       - Dense(#classes, softmax)

  2. **Temporal CNN (`MODE="cnn"`, default)**
     - Input: `(WIN, V_feat)`
     - Conv1D(64, k=3, ReLU, L2)
     - Conv1D(128, k=3, ReLU, L2)
     - BatchNorm
     - GlobalAveragePooling1D
     - Dense(256, ReLU, L2) → Dropout
     - Dense(#classes, softmax)

  3. **BiLSTM (`MODE="lstm"`)**
     - BiLSTM(128, return_sequences=True)
     - BiLSTM(64)
     - Dense(128, ReLU, L2) → Dropout
     - Dense(#classes, softmax)

  4. **CNN-BiLSTM (`MODE="cnn_lstm"`)**
     - Conv1D(64, k=5, ReLU, L2) → MaxPool1D
     - BiLSTM(64)
     - Dense(128, ReLU, L2) → Dropout
     - Dense(#classes, softmax)

  All models use:

  - Optimizer: `AdamW` (if available) or `Adam`, lr = `LR`.
  - Loss:
    - Sparse categorical cross-entropy, or
    - Label-smoothed variant when `LABEL_SMOOTH_EPS > 0`.
  - Regularization:
    - `DROPOUT`
    - `L2` weight decay.
  - Callbacks:
    - `ModelCheckpoint` (best `val_loss`).
    - `ReduceLROnPlateau`.
    - `EarlyStopping` (`EARLY_STOP_PATIENCE`).

  ---

  ## 6. Explainability: Saliency & Integrated Gradients

  When `EXPLAIN_AFTER_TRAIN = True`, the script computes feature attributions
  on a subset of validation windows.

  ### Methods

  - **Saliency** (`"saliency"`):
    - Computes gradients of the predicted class score w.r.t. inputs.
    - Implemented with `tf.GradientTape`.
    - Attributions: same shape as input `(WIN, V_feat)` per window.

  - **Integrated Gradients** (`"ig"`):
    - Path integral from a baseline (default zeros) to the input.
    - Controlled by `IG_STEPS`.
    - Implemented manually with `tf.GradientTape` loops.

  Configure methods via:

  ```python
  EXPLAIN_METHODS = ("saliency", "ig")
  ```

  ### Aggregation

  For the selected windows (per class):

  1. Compute attributions for each method.
  2. Optionally take absolute values (`EXPLAIN_USE_ABS=True`).
  3. Reduce across time (mean/sum) to get `(N, V_feat)`.
  4. Average across samples to obtain:
     - Global importance vector `(V_feat,)`.
     - Per-class importance vectors `(V_feat,)` for each class.

  ### Exported explanation outputs

  In `OUT_DIR/explain/`:

  - `feature_topk_global.csv`
    - Ranked list of the top `EXPLAIN_TOPK` features by global importance.
  - `feature_topk_class-XX_<label>.csv`
    - Per-class top features.

  ### Voxelwise NIfTI attribution maps

  If `EXPLAIN_EXPORT_VOX = True`:

  - Uses `META_BY_SUB` to:
    - Invert PCA (if used) via `components_.T @ feature_vector`.
    - Reinsert feature importances into each subject’s mask.
  - Normalizes per subject, averages across subjects.
  - Writes one NIfTI per class:
    - `attribution_class-XX_<label>.nii.gz`

  These maps highlight spatial regions driving the model’s decisions.

  ---

  ## 7. Training & Evaluation

  ### Default split

  - Random window-level split:
    - `VAL_SPLIT` proportion for validation.
    - The rest for training.

  ### Subject-wise CV (optional)

  - If `SUBJECT_WISE_CV = True` and enough subjects:
    - Perform k-fold CV over subjects.
    - Train/evaluate per fold.
    - Summarize metrics in `cv_summary.json`.

  ### Outputs

  In `OUT_DIR`:

  - `model.keras` – best model (by validation loss).
  - `labels.json` – ordered class names.
  - `report.json` – configuration + final validation metrics.
  - `explain/` – CSVs + NIfTI attribution volumes (if enabled).

  ---

  ## 8. Configuration Reference

  All options live in the `USER CONFIG` block:

  - **Data**
    - `BIDS_DIR`
    - `TASK`
    - `SUBJECTS`
    - `RUN`

  - **Timing / Labels**
    - `TR_OVERRIDE`
    - `DISCARD_N`
    - `HRF_LAG_SEC`
    - `EDGE_TRIM`

  - **Preprocessing**
    - `VOXEL_ISO`
    - `SMOOTH_SIGMA_TR`
    - `PCA_K_SPATIAL`

  - **Windowing**
    - `WIN`, `STRIDE`
    - `MIN_LABEL_FRAC`
    - `MAJ_PROP_REQ`

  - **Label selection**
    - `CATEGORY_COL_PREFERENCE`
    - `INCLUDE_LABELS`
    - `EXCLUDE_LABELS`

  - **Model & Training**
    - `MODE`
    - `VAL_SPLIT`, `EPOCHS`, `BATCH_SIZE`
    - `LR`, `DROPOUT`, `L2`
    - `EARLY_STOP_PATIENCE`
    - `CLASS_BALANCE`
    - `LABEL_SMOOTH_EPS`

  - **Explainability**
    - `EXPLAIN_AFTER_TRAIN`
    - `EXPLAIN_METHODS`
    - `IG_STEPS`
    - `EXPLAIN_TOPK`
    - `EXPLAIN_SAMPLES_PER_CLASS`
    - `EXPLAIN_USE_ABS`
    - `EXPLAIN_EXPORT_VOX`

  - **Evaluation**
    - `SUBJECT_WISE_CV`
    - `CV_FOLDS`

  - **Output / Reproducibility**
    - `OUT_DIR`
    - `SEED`

  ---

  ## 9. Installation & Usage

  ### Dependencies

  Install via `pip` (example):

  ```bash
  pip install numpy pandas scipy nibabel nilearn scikit-learn tensorflow pybids
  ```

  Make sure you have a working TensorFlow installation compatible with your environment.

  ### Run the script

  1. Download and unpack the BIDS dataset (e.g. ds004302) so that:
     - `BIDS_DIR` points to its root.
  2. Adjust configuration in the `USER CONFIG` block if needed.
  3. Run:

  ```bash
  python speech_bids_end2end_notebook_explain.py
  ```

  Check `OUT_DIR` for models, metrics, and explanation outputs.

  ---

  ## 10. Notes & Tips

  - Start with fewer subjects or fewer epochs to validate that everything runs.
  - Inspect `report.json` and the confusion matrix to verify label mapping.
  - Use `INCLUDE_LABELS` / `EXCLUDE_LABELS` to focus on specific speech conditions.
  - Use NIfTI attribution maps to relate model behavior back to neuroanatomy.

  This script is intended as a clear, hackable baseline for interpretable
  end-to-end fMRI decoding on BIDS datasets.
