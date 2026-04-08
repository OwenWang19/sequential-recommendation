"""
Run ablation studies:
1. Sequence length: 10, 20, 30, 50
2. Number of attention heads: 1, 2, 4
3. Negative sampling: uniform vs popularity-weighted
4. Model comparison: BPR-MF, GRU4Rec, SASRec, SASRec+
"""

import os
import json
import subprocess
import sys


SAVE_DIR = "results"
os.makedirs(SAVE_DIR, exist_ok=True)


def run_experiment(name, args_dict):
    """Run a single training experiment."""
    cmd = [sys.executable, "train.py"]
    for k, v in args_dict.items():
        cmd.extend([f"--{k}", str(v)])

    save_dir = os.path.join(SAVE_DIR, name)
    cmd.extend(["--save_dir", save_dir])

    print(f"\n{'='*60}")
    print(f"  Experiment: {name}")
    print(f"  Args: {args_dict}")
    print(f"{'='*60}\n")

    subprocess.run(cmd, check=True)

    # Read results
    model_name = args_dict.get("model", "sasrec_plus")
    history_path = os.path.join(save_dir, f"{model_name}_history.json")
    if os.path.exists(history_path):
        with open(history_path) as f:
            history = json.load(f)
        return history.get("test_metrics", {})
    return {}


def main():
    all_results = {}
    base_args = {
        "epochs": 50,
        "batch_size": 256,
        "lr": 1e-3,
        "embed_dim": 64,
        "num_heads": 2,
        "num_layers": 2,
        "patience": 10,
    }

    # --- 1. Model comparison ---
    print("\n" + "=" * 60)
    print("  ABLATION 1: Model Comparison")
    print("=" * 60)

    for model in ["bprmf", "gru4rec", "sasrec", "sasrec_plus"]:
        args = {**base_args, "model": model}
        name = f"model_{model}"
        results = run_experiment(name, args)
        all_results[name] = results

    # --- 2. Sequence length ---
    print("\n" + "=" * 60)
    print("  ABLATION 2: Sequence Length")
    print("=" * 60)

    for seq_len in [10, 20, 30, 50]:
        args = {**base_args, "model": "sasrec_plus", "max_seq_len": seq_len}
        name = f"seqlen_{seq_len}"
        results = run_experiment(name, args)
        all_results[name] = results

    # --- 3. Attention heads ---
    print("\n" + "=" * 60)
    print("  ABLATION 3: Number of Attention Heads")
    print("=" * 60)

    for heads in [1, 2, 4]:
        args = {**base_args, "model": "sasrec_plus", "num_heads": heads}
        name = f"heads_{heads}"
        results = run_experiment(name, args)
        all_results[name] = results

    # --- Save all ---
    results_path = os.path.join(SAVE_DIR, "ablation_results.json")
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nAll results saved to {results_path}")


if __name__ == "__main__":
    main()
