#!/usr/bin/env python3
"""
Universal Experiment Runner
Executes training experiments with pluggable configurations
"""

import sys
import argparse
from pathlib import Path
import importlib

# Set up paths
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def get_experiment_class(experiment_name: str):
    """
    Dynamically import experiment class
    
    Args:
        experiment_name: Name of experiment (e.g., 'v1_baseline', 'v2_feature_selection')
        
    Returns:
        Experiment class
    """
    # Map experiment names to module paths and class names
    experiment_map = {
        'v1_baseline': ('src.train.experiments.schizophrenia_fmri.v1_baseline', 'V1BaselineExperiment'),
        'v2_feature_selection': ('src.train.experiments.schizophrenia_fmri.v2_feature_selection', 'V2FeatureSelectionExperiment'),
    }
    
    if experiment_name not in experiment_map:
        available = ', '.join(experiment_map.keys())
        raise ValueError(
            f"Unknown experiment: {experiment_name}\n"
            f"Available experiments: {available}"
        )
    
    module_path, class_name = experiment_map[experiment_name]
    
    # Import module and get class
    module = importlib.import_module(module_path)
    experiment_class = getattr(module, class_name)
    
    return experiment_class


def main():
    parser = argparse.ArgumentParser(
        description='Run training experiments with configurable pipelines',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run V1 baseline with default config
  python scripts/run_experiment.py --experiment v1_baseline
  
  # Run V2 feature selection with default config
  python scripts/run_experiment.py --experiment v2_feature_selection
  
  # Run with custom config
  python scripts/run_experiment.py --experiment v1_baseline --config my_config.yaml
  
  # List available experiments
  python scripts/run_experiment.py --list

Available Experiments:
  v1_baseline           - Full 6670 features, no selection (baseline ~61% accuracy)
  v2_feature_selection  - Literature-based ROI filtering (target >65% accuracy)
  
Future Experiments:
  v3_data_augmentation  - Temporal jittering + noise injection
  v4_transfer_learning  - Pre-trained on larger dataset
        """
    )
    
    parser.add_argument(
        '--experiment',
        type=str,
        help='Name of experiment to run (e.g., v1_baseline, v2_feature_selection)'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='Path to experiment config YAML (default: configs/experiments/<experiment>.yaml)'
    )
    
    parser.add_argument(
        '--list',
        action='store_true',
        help='List all available experiments and exit'
    )
    
    args = parser.parse_args()
    
    # Handle --list
    if args.list:
        print("\nAvailable Experiments:")
        print("=" * 60)
        print("\nv1_baseline")
        print("  Description: Baseline training with all 6670 FC features")
        print("  Config:      configs/experiments/v1_baseline.yaml")
        print("  Accuracy:    ~61% (current baseline)")
        print()
        print("v2_feature_selection")
        print("  Description: Literature-based feature selection")
        print("  Config:      configs/experiments/v2_feature_selection.yaml")
        print("  Accuracy:    Target >65%")
        print()
        return
    
    # Validate arguments
    if not args.experiment:
        parser.error("--experiment is required (or use --list to see options)")
    
    # Determine config path
    if args.config:
        config_path = Path(args.config)
    else:
        config_path = PROJECT_ROOT / "configs" / "experiments" / f"{args.experiment}.yaml"
    
    if not config_path.exists():
        print(f"❌ Config file not found: {config_path}")
        print(f"\nDefault config location: configs/experiments/{args.experiment}.yaml")
        print(f"Or specify custom config with --config <path>")
        sys.exit(1)
    
    print(f"\n{'='*70}")
    print(f"UNIVERSAL EXPERIMENT RUNNER")
    print(f"{'='*70}")
    print(f"Experiment: {args.experiment}")
    print(f"Config:     {config_path}")
    print(f"{'='*70}\n")
    
    try:
        # Get experiment class
        experiment_class = get_experiment_class(args.experiment)
        
        # Instantiate experiment with config
        experiment = experiment_class(config_path=config_path)
        
        # Run experiment
        results = experiment.run()
        
        # Print final summary
        print(f"\n{'='*70}")
        print("EXPERIMENT RUNNER: SUCCESS ✓")
        print(f"{'='*70}")
        print(f"Experiment:  {args.experiment}")
        print(f"Model:       {results['version_id']}")
        print(f"Accuracy:    {results['metrics']['test_acc']:.3f}")
        print(f"ROC-AUC:     {results['metrics']['test_auc']:.3f}")
        if 'n_features_selected' in results:
            print(f"Features:    {results['n_features_selected']} / 6670")
        print(f"{'='*70}\n")
        
        print("Next steps:")
        print("  1. Restart backend: docker compose restart backend")
        print("  2. Model automatically loaded from registry")
        print("  3. Test with frontend or API")
        print()
        
    except Exception as e:
        print(f"\n❌ EXPERIMENT FAILED")
        print(f"   {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
