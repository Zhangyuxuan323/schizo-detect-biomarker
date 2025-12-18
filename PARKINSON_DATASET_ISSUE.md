# Parkinson's fMRI Training - Dataset Issue

## Problem Identified

The downloaded dataset (**ds004392**) contains:
- ✅ 58 Parkinson's Disease patients
- ❌ **NO healthy controls**

This makes it **unsuitable for binary classification** (Healthy vs PD).

## Current Status

The Parkinson's fMRI task is set to **"development" mode** in the task registry until a suitable dataset is obtained.

## Solutions

### Option 1: Find Alternative Dataset (Recommended)

Search for Parkinson's datasets with both patients and controls:
- **ds000245** (OpenNeuro) - May have controls
- **PPMI** (Parkinson's Progression Markers Initiative) - Requires separate access
- **NeuroVault** collections
- Other OpenNeuro datasets

### Option 2: Use Cognitive Stratification (Temporary Workaround)

Use the cognitive test scores in `phenotype/cognitive_domains.tsv` to split PD patients into two groups:
- **High cognitive function** (proxy for early/mild PD)
- **Low cognitive function** (proxy for advanced PD)

This is NOT ideal but could demonstrate the pipeline works.

### Option 3: Keep System as Single-Task

Continue with only the schizophrenia detection task until a proper Parkinson's dataset is found.

## Recommended Next Steps

1. **Immediate**: Keep Parkinson's task as `status: 'development', enabled: False`
2. **Short-term**: Search OpenNeuro/other repositories for PD datasets with controls
3. **Long-term**: Consider adding other neurological diseases (Alzheimer's, etc.) that have better public datasets

## Current System State

The multi-task system is fully functional with:
- ✅ **Schizophrenia fMRI**: Production ready, 72% accuracy
- ⏸️ **Parkinson's fMRI**: Awaiting suitable dataset
- ⏸️ **Parkinson's MRI**: Future work (structural imaging)

The infrastructure (task registry, frontend, API) supports multiple tasks and is ready when a suitable Parkinson's dataset is obtained.
