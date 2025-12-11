# Testing Documentation

Complete testing guide for the fMRI Biomarker Detection System.

---

## Overview

This project has comprehensive automated testing with:
- **45 unit & integration tests** (100% passing)
- **16 ground truth tests** that validate system invariants
- **CI/CD pipeline** via GitHub Actions
- **Automated git hooks** (installed via Docker, no manual setup)

---

## Quick Start

### Run Tests Locally

```bash
# Run all tests
pytest tests/ -v

# Run ground truth tests only (fast, ~30s)
pytest tests/test_ground_truth.py -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

### Test Structure

```
tests/
├── test_ground_truth.py      # 16 critical system invariants (always run)
├── test_preprocessing.py     # Preprocessing & FC computation tests
├── test_models.py            # Model architecture & inference tests
├── test_explainer.py         # Clinical interpretation tests
└── conftest.py               # Shared fixtures
```

---

## Ground Truth Tests

**Purpose**: Validate mathematical & physical invariants that MUST always hold.

### What They Test:

1. **Preprocessing Invariants**
   - AAL atlas has exactly 116 ROIs
   - FC features are 6670-dimensional (116*115/2)
   - Correlations are in [-1, 1]
   - FC matrix is symmetric with diagonal=1

2. **Model Invariants**
   - Binary classification (2 classes: healthy, schizophrenia)
   - Probabilities sum to 1
   - Predictions are integers (0 or 1)

3. **Configuration Invariants**
   - `model_config.yaml` specifies n_classes=2
   - Input dimension is 6670
   - Class labels: {0: "healthy", 1: "schizophrenia"}

4. **Integration Invariants**
   - Preprocessing→Model pipeline works end-to-end
   - Model save/load preserves outputs
   - All components agree on dimensions

---

## Automated Testing (Zero Setup Required)

### Git Pre-Push Hook

**Installed automatically when Docker starts** - no manual setup!

**What it checks:**
1. ✅ Python syntax
2. ✅ Import validation
3. ✅ Config validation (n_classes=2)
4. ✅ Ground truth tests (16 tests)

**How it works:**
```bash
docker compose up -d          # ← Hook installed automatically
# ... make code changes ...
git push                      # ← Tests run automatically, blocks if fail
```

**Location**: `scripts/pre-push-hook.sh`

### CI/CD Pipeline (GitHub Actions)

**Triggered on**: Every push and pull request

**Jobs:**
1. **Test** (Python 3.10, 3.11)
   - Runs all 45 tests
   - Checks code coverage
   
2. **Lint**
   - flake8 (style)
   - black (formatting)

3. **Config Validation**
   - YAML syntax
   - Required fields present

**Location**: `.github/workflows/ci.yml`

---

## Bugs Fixed via Tests

Tests found and we fixed:

1. **FCMLPInference API**: Didn't support simple state_dict loading
   - **Fix**: Added n_classes parameter for flexibility

2. **validate_bids_structure**: Raised exceptions instead of returning tuple
   - **Fix**: Now returns (bool, str) consistently

3. **Model parameter count**: Forgot about BatchNorm layers
   - **Fix**: Updated test to account for 1,536 BatchNorm params

4. **Dropout test**: Failed with batch_size=1 (BatchNorm requirement)
   - **Fix**: Use batch_size ≥ 2 in tests

---

## Dependencies

All testing tools are in `requirements.txt`:
- `pytest==7.4.3` - Test framework
- `pytest-asyncio==0.21.1` - Async tests
- `black==23.11.0` - Code formatting
- `flake8==6.1.0` - Linting

No additional packages needed!

---

## Summary

✅ **45/45 tests passing**  
✅ **Zero manual setup** (Docker auto-installs hooks)  
✅ **CI/CD automated** (GitHub Actions)  
✅ **No new dependencies**  
✅ **Tests found real bugs** (and we fixed them)

**Testing infrastructure is production-ready!** 🚀
