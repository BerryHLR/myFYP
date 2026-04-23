#!/usr/bin/env python3
"""Export all trained models into frontend model-results bundles."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPORT_SCRIPT = PROJECT_ROOT / "scripts" / "export_convlstm_results.py"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "debris-flow-vision-main" / "public" / "model-results"
DEFAULT_MODELS_CANDIDATES = [
    PROJECT_ROOT / "models",
    PROJECT_ROOT / "artifacts" / "models",
]
DEFAULT_TEST_X_CANDIDATES = [
    PROJECT_ROOT / "test_x.npy",
    PROJECT_ROOT / "dataset" / "debris flow" / "test_x.npy",
    PROJECT_ROOT / "artifacts" / "datasets" / "debris flow" / "test_x.npy",
    PROJECT_ROOT / "artifacts" / "datasets" / "test_x.npy",
]
DEFAULT_TEST_Y_CANDIDATES = [
    PROJECT_ROOT / "test_y.npy",
    PROJECT_ROOT / "dataset" / "debris flow" / "test_y.npy",
    PROJECT_ROOT / "artifacts" / "datasets" / "debris flow" / "test_y.npy",
    PROJECT_ROOT / "artifacts" / "datasets" / "test_y.npy",
]

RUN_DEFS = [
    {
        "run_id": "baseline-convlstm-33",
        "label": "Baseline ConvLSTM",
        "model_name": "convlstm",
        "model_file": "baseline_convlstm.keras",
        "stats_file": "baseline_convlstm_stats.npz",
        "metrics_file": "baseline_convlstm_metrics.json",
        "prediction_mode": "auto",
    },
    {
        "run_id": "residual-convlstm-33",
        "label": "Residual ConvLSTM",
        "model_name": "convlstm",
        "model_file": "residual_convlstm.keras",
        "stats_file": "residual_convlstm_stats.npz",
        "metrics_file": "residual_convlstm_metrics.json",
        "prediction_mode": "delta",
    },
    {
        "run_id": "residual-transformer-33",
        "label": "Residual Transformer",
        "model_name": "transformer",
        "model_file": "residual_transformer.keras",
        "stats_file": "residual_transformer_stats.npz",
        "metrics_file": "residual_transformer_metrics.json",
        "prediction_mode": "delta",
    },
    {
        "run_id": "residual-unet-33",
        "label": "Residual U-Net",
        "model_name": "unet",
        "model_file": "residual_unet.keras",
        "stats_file": "residual_unet_stats.npz",
        "metrics_file": "residual_unet_metrics.json",
        "prediction_mode": "delta",
    },
    {
        "run_id": "residual-swin-unet-33",
        "label": "Residual Swin-UNet",
        "model_name": "swin-unet",
        "model_file": "residual_swin_unet.keras",
        "stats_file": "residual_swin_unet_stats.npz",
        "metrics_file": "residual_swin_unet_metrics.json",
        "prediction_mode": "delta",
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export all model results for the dashboard.")
    parser.add_argument(
        "--models-dir",
        default="",
        help="Directory containing model .keras and *_stats.npz files. Auto-detected when omitted.",
    )
    parser.add_argument(
        "--test-x-path",
        default="",
        help="Path to test_x.npy. Auto-detected when omitted.",
    )
    parser.add_argument(
        "--test-y-path",
        default="",
        help="Path to test_y.npy. Auto-detected when omitted.",
    )
    parser.add_argument(
        "--output-root",
        default=str(DEFAULT_OUTPUT_ROOT),
        help="Dashboard model-results output root.",
    )
    parser.add_argument(
        "--feature-set",
        default="feature-33",
        help="Feature set id passed to export script.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of representative samples exported per run.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Batch size used for model inference during export.",
    )
    parser.add_argument(
        "--lpips-mode",
        choices=["auto", "off", "required"],
        default="auto",
        help="LPIPS calculation mode forwarded to export_convlstm_results.py.",
    )
    return parser.parse_args()


def resolve_existing_path(candidates: list[Path], label: str) -> Path:
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Unable to locate {label}. Tried: {', '.join(str(p) for p in candidates)}")


def build_runs(models_root: Path) -> list[dict[str, str]]:
    runs: list[dict[str, str]] = []
    for run_def in RUN_DEFS:
        model_path = models_root / run_def["model_file"]
        stats_path = models_root / run_def["stats_file"]
        metrics_path = models_root / run_def["metrics_file"]
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        if not stats_path.exists():
            raise FileNotFoundError(f"Stats file not found: {stats_path}")
        runs.append(
            {
                "run_id": run_def["run_id"],
                "label": run_def["label"],
                "model_name": run_def["model_name"],
                "prediction_mode": run_def["prediction_mode"],
                "model_path": str(model_path),
                "stats_path": str(stats_path),
                "metrics_path": str(metrics_path) if metrics_path.exists() else "",
            }
        )
    return runs


def load_precomputed_test_metrics(metrics_path: Path) -> dict[str, float]:
    """Read test metrics from *_metrics.json generated during model training."""
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    test_metrics = payload.get("test_metrics")
    if not isinstance(test_metrics, dict):
        raise ValueError(f"{metrics_path} has no valid 'test_metrics' object.")

    merged: dict[str, float] = {}
    for key in ["mae", "mse", "rmse", "r2", "correlation", "ssim", "lpips", "psnr"]:
        value = test_metrics.get(key)
        if isinstance(value, (int, float)):
            merged[key] = float(value)
    return merged


def inject_precomputed_overall_metrics(results_json_path: Path, metrics_path: Path) -> None:
    """Override bundle summary.overallMetrics with training-exported test metrics."""
    if not results_json_path.exists():
        raise FileNotFoundError(f"results.json not found: {results_json_path}")

    precomputed_metrics = load_precomputed_test_metrics(metrics_path)
    if not precomputed_metrics:
        return

    bundle = json.loads(results_json_path.read_text(encoding="utf-8"))
    summary = bundle.setdefault("summary", {})
    overall = summary.get("overallMetrics")
    if not isinstance(overall, dict):
        overall = {}
    overall.update(precomputed_metrics)
    summary["overallMetrics"] = overall

    notes = summary.get("notes")
    if not isinstance(notes, list):
        notes = []
    override_note = f"Overall metrics sourced from precomputed test_metrics: {metrics_path.name}"
    if override_note not in notes:
        notes.append(override_note)
    summary["notes"] = notes

    results_json_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")


def main() -> int:
    args = parse_args()

    if not EXPORT_SCRIPT.exists():
        print(f"Export script not found: {EXPORT_SCRIPT}", file=sys.stderr)
        return 1

    models_root = (
        Path(args.models_dir).resolve()
        if args.models_dir.strip()
        else resolve_existing_path(DEFAULT_MODELS_CANDIDATES, "models directory")
    )
    test_x_path = (
        Path(args.test_x_path).resolve()
        if args.test_x_path.strip()
        else resolve_existing_path(DEFAULT_TEST_X_CANDIDATES, "test_x.npy")
    )
    test_y_path = (
        Path(args.test_y_path).resolve()
        if args.test_y_path.strip()
        else resolve_existing_path(DEFAULT_TEST_Y_CANDIDATES, "test_y.npy")
    )
    output_root = Path(args.output_root).resolve()

    runs = build_runs(models_root)
    output_root.mkdir(parents=True, exist_ok=True)

    print(f"Using models dir: {models_root}")
    print(f"Using test_x: {test_x_path}")
    print(f"Using test_y: {test_y_path}")
    print(f"Writing output to: {output_root}")

    for run in runs:
        output_dir = output_root / run["run_id"]
        cmd = [
            sys.executable,
            str(EXPORT_SCRIPT),
            "--model-path",
            run["model_path"],
            "--stats-path",
            run["stats_path"],
            "--test-x-path",
            str(test_x_path),
            "--test-y-path",
            str(test_y_path),
            "--feature-set",
            args.feature_set,
            "--run-id",
            run["run_id"],
            "--output-dir",
            str(output_dir),
            "--label",
            run["label"],
            "--model-name",
            run["model_name"],
            "--prediction-mode",
            run["prediction_mode"],
            "--top-k",
            str(args.top_k),
            "--batch-size",
            str(args.batch_size),
            "--lpips-mode",
            args.lpips_mode,
        ]

        print(f"\n=== Exporting {run['run_id']} ===")
        print(" ".join(cmd))
        subprocess.run(cmd, check=True, cwd=PROJECT_ROOT)

        metrics_path_raw = run.get("metrics_path", "")
        if metrics_path_raw:
            metrics_path = Path(metrics_path_raw)
            results_json_path = output_dir / "results.json"
            inject_precomputed_overall_metrics(results_json_path, metrics_path)
            print(f"Injected precomputed overall metrics from: {metrics_path}")
        else:
            print("No precomputed metrics json found; using metrics computed during export.")

    print(f"\nAll model bundles exported to: {output_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
