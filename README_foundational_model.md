name: speech-bids-end2end
description: >
  End-to-end BIDS fMRI pipeline for the OpenNeuro ds004302 speech task (or compatible
  BIDS datasets), converting raw 4D BOLD data into labeled temporal windows and
  training neural sequence models (MLP / 1D-CNN / LSTM / CNN-LSTM).

readme: |
  # Speech BIDS End-to-End fMRI Classification Pipeline

  This repository provides a single, notebook-friendly Python script for training and evaluating
  an end-to-end fMRI classifier on a BIDS dataset, using the **OpenNeuro ds004302 (speech)**
  dataset as a default example. The pipeline converts raw 4D BOLD images into labeled temporal
  windows and trains neural models to classify experimental conditions (e.g. *words*,
  *sentences*, *reversed speech*).

  The script is designed to be:

  - **Fully end-to-end**: from BIDS structure → preprocessing → windowing → model training → evaluation.
  - **Configurable**: key parameters are declared once in a `USER CONFIG` block.
  - **Re-usable**: can be pointed at other (compatible) BIDS datasets with minimal changes.

  ---

  ## 1. Pipeline Overview

  **Script:** `speech_bids_end2end_notebook.py`

  **High-level steps:**

  1. Build a BIDS layout with `BIDSLayout`.
  2. For each subject:
     - Load the chosen `task-speech` BOLD run.
     - Preprocess and mask the BOLD series.
     - Align BOLD time series with event annotations.
     - Slice the time series into fixed-length labeled windows.
  3. Concatenate all subject windows into a single dataset.
  4. Train a neural model (MLP / CNN / LSTM / CNN-LSTM) on these windows.
  5. Evaluate on a held-out validation split and save metrics + configuration.

  The pipeline assumes a **multi-class classification** problem defined by labels in the
  BIDS `*_events.tsv` files.

  ---

  ## 2. Dataset & Task

  ### Default dataset

  - **1.0.1)
  - **Task:** `task-speech`
  - **Paradigm:** Auditory speech perception with multiple stimulus conditions
    (e.g. meaningful speech vs control conditions) as documented in the dataset metadata.

  ### BIDS expectations

  The script assumes a standard BIDS structure:

  - Functional runs:
    - `sub-*/func/sub-*_task-speech_bold.nii[.gz]`
  - Events:
    - `sub-*/func/sub-*_task-speech_events.tsv`
  - Condition labels are taken from the first available column in:
    - `["trial_type","category","stim","stimulus","condition","cond","label"]`

  You can adapt to other BIDS datasets by changing:
  `BIDS_DIR`, `TASK`, `RUN`, `CATEGORY_COL_PREFERENCE`, `INCLUDE_LABELS`, `EXCLUDE_LABELS`.

  ---

  ## 3. Preprocessing

  Implemented with **NiBabel** and **Nilearn** for transparency and reproducibility.

  For each subject:

  1. **Load BOLD**
     - Load the run via `BIDSLayout` and `nibabel.load`.
     - Use TR from header unless `TR_OVERRIDE` is set.

  2. **Brain Mask**
     - Estimate a brain mask using `nilearn.masking.compute_epi_mask`.

  3. **Temporal Cleaning**
     - `nilearn.image.clean_img` with:
       - `detrend=True`
       - `standardize="zscore_sample"`
     - Drop initial `DISCARD_N` volumes to remove non–steady-state effects.

  4. **Spatial Resampling & Masking**
     - Resample to isotropic `VOXEL_ISO` (default 4 mm) via `resample_img`.
     - Resample mask to functional grid via `resample_to_img`.
     - Extract masked voxels into `X_ts` of shape `(T, V)`.

  5. **Temporal Smoothing (optional)**
     - Apply Gaussian smoothing across time with `SMOOTH_SIGMA_TR` (in TR units).

  6. **Spatial PCA (optional)**
     - If `PCA_K_SPATIAL > 0`, reduce voxel dimension from `V` to `PCA_K_SPATIAL`
       with `sklearn.decomposition.PCA`.
     - This compresses spatial information into components, improving efficiency.

  **Output per subject:** cleaned features `X_ts (T, V_feat)` and label vector `y (T,)`.

  ---

  ## 4. Label Construction & Windowing

  ### Label vector

  From each subject’s events file:

  1. Choose a label column from `CATEGORY_COL_PREFERENCE`.
  2. Apply optional label filters:
     - `INCLUDE_LABELS` to keep only specific conditions.
     - `EXCLUDE_LABELS` to drop noise/silence conditions.
  3. Build a time-series label vector `y`:
     - Length = number of TRs after preprocessing.
     - Each TR gets a class index or `-1` (unlabeled).
     - `HRF_LAG_SEC` shifts labels to approximate the hemodynamic lag.
     - `EDGE_TRIM` trims onset/offset edges to reduce label ambiguity.

  ### Sliding windows

  To convert continuous time series into samples:

  - `WIN`: window size in TRs.
  - `STRIDE`: step size in TRs.

  For each window:

  - Keep if:
    - At least `MIN_LABEL_FRAC` of TRs have valid labels.
    - A single class covers at least `MAJ_PROP_REQ` of labeled TRs.
  - Assign the majority class as the window label.

  All retained windows are concatenated:

  - `Xw`: shape `(N_windows, WIN, V_feat)`
  - `yw`: shape `(N_windows,)`

  Optional **class balancing** (`CLASS_BALANCE=True`) downsamples classes to equal counts.

  ---

  ## 5. Models

  The script provides a small model zoo for sequence classification:

  1. **MLP (`MODE="mlp"`)**
     - Uses window-wise mean & std features (`windows_to_features_meanstd`).
     - Architecture:
       - Dense(512, ReLU) → Dropout
       - Dense(256, ReLU) → Dropout
       - Dense(#classes, softmax)

  2. **Temporal CNN (`MODE="cnn"`, default)**
     - Input: `(WIN, V_feat)`
     - Conv1D(64, k=3, ReLU, L2)
     - Conv1D(128, k=3, ReLU, L2)
     - BatchNorm
     - GlobalAveragePooling1D
     - Dense(256, ReLU) + Dropout
     - Dense(#classes, softmax)
     - Captures short-range temporal patterns in the BOLD response.

  3. **BiLSTM (`MODE="lstm"`)**
     - Bidirectional LSTM(128, return_sequences=True)
     - Bidirectional LSTM(64)
     - Dense(128, ReLU) + Dropout
     - Dense(#classes, softmax)

  4. **CNN-BiLSTM (`MODE="cnn_lstm"`)**
     - Conv1D(64, k=5, ReLU, L2) + MaxPool1D
     - Bidirectional LSTM(64)
     - Dense(128, ReLU) + Dropout
     - Dense(#classes, softmax)

  All models use:

  - Optimizer: `AdamW` (if available) or `Adam`, with learning rate `LR`.
  - Loss:
    - Sparse categorical cross-entropy, or
    - Label-smoothed variant when `LABEL_SMOOTH_EPS > 0`.
  - Regularization: `DROPOUT` and `L2`.

  ---

  ## 6. Training & Evaluation

  ### Split strategy

  Default: **window-level** split (not subject-wise):

  - Shuffle all windows.
  - Take `VAL_SPLIT` fraction as validation.
  - Remaining windows form the training set.

  Optional: **subject-wise k-fold CV** (if `SUBJECT_WISE_CV=True` and enough subjects):

  - Construct folds over subjects, not windows.
  - Train/evaluate separately per fold and summarize.

  ### Class weights

  - Use `compute_class_weight` to derive `class_weight` for imbalanced labels.
  - Combined with downsampling (if enabled) to stabilize learning.

  ### Callbacks

  - `ModelCheckpoint`: save best model (`model.keras`) by validation loss.
  - `ReduceLROnPlateau`: reduce LR on plateaus.
  - `EarlyStopping`: stop if no improvement for `EARLY_STOP_PATIENCE` epochs.

  ### Outputs

  After training, the script reports:

  - Confusion matrix on validation set.
  - `classification_report` (precision, recall, F1 per class).
  - Files in `OUT_DIR`:
    - `model.keras` – best model weights.
    - `labels.json` – ordered list of class names.
    - `report.json` – configuration + final validation metrics.

  ---

  ## 7. Configuration Reference

  All configurable options live in the **USER CONFIG** block:

  - **Data**
    - `BIDS_DIR`: BIDS root directory.
    - `TASK`: task label (default `"speech"`).
    - `SUBJECTS`: list of subject IDs or `None` for all.
    - `RUN`: specific run index or `None` for first available.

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

  - **Label filters**
    - `CATEGORY_COL_PREFERENCE`
    - `INCLUDE_LABELS`
    - `EXCLUDE_LABELS`

  - **Model & Training**
    - `MODE` ("mlp", "cnn", "lstm", "cnn_lstm")
    - `VAL_SPLIT`, `EPOCHS`, `BATCH_SIZE`
    - `LR`, `DROPOUT`, `L2`
    - `EARLY_STOP_PATIENCE`
    - `CLASS_BALANCE`
    - `LABEL_SMOOTH_EPS`

  - **Evaluation**
    - `SUBJECT_WISE_CV`
    - `CV_FOLDS`

  - **Output / Reproducibility**
    - `OUT_DIR`
    - `SEED`

  ---

  ## 8. Usage

  ### 1. Install dependencies

  Example (pip):

  ```bash
  pip install numpy pandas scipy nibabel nilearn scikit-learn tensorflow pybids

