#!/usr/bin/env python3
"""
Export ConvLSTM predictions, metrics, and heatmap images into the frontend's
public/model-results directory.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List


FEATURE_SET_CHANNELS: Dict[str, List[str]] = {
    "feature-19": [
        "v_50",
        "v_100",
        "v_700",
        "q_50",
        "q_150",
        "q_100",
        "q_600",
        "2t",
        "q_700",
        "q_500",
        "q_300",
        "v_600",
        "10u",
        "v_500",
        "q_250",
        "q_400",
        "q_850",
        "v_400",
        "t_200",
    ],
    "feature-33": [
        "2t",
        "10u",
        "10v",
        "hgtn_200",
        "hgtn_500",
        "hgtn_700",
        "hgtn_850",
        "hgtn_925",
        "hgtn_1000",
        "u_200",
        "u_500",
        "u_700",
        "u_850",
        "u_925",
        "u_1000",
        "v_200",
        "v_500",
        "v_700",
        "v_850",
        "v_925",
        "v_1000",
        "t_200",
        "t_500",
        "t_700",
        "t_850",
        "t_925",
        "t_1000",
        "q_200",
        "q_500",
        "q_700",
        "q_850",
        "q_925",
        "q_1000",
    ],
}

SAMPLE_VIEWS = [
    {"id": "input_tminus2", "label": "T-2 Hours (Input Data)", "filename": "input_t-2.png"},
    {"id": "input_tminus1", "label": "T-1 Hour (Input Data)", "filename": "input_t-1.png"},
    {"id": "prediction", "label": "T0 (Model Prediction)", "filename": "prediction.png"},
    {"id": "ground_truth", "label": "T0 (Ground Truth / Actual)", "filename": "ground_truth.png"},
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export ConvLSTM results to the frontend bundle format.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument("--feature-set", required=True, choices=sorted(FEATURE_SET_CHANNELS.keys()))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--label", default="")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--channel-names", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import train_test_split
    from tensorflow.keras.models import load_model

    model_path = Path(args.model_path).resolve()
    dataset_path = Path(args.dataset_path).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    channel_names = parse_channel_names(args.channel_names, args.feature_set)

    dataset = np.load(dataset_path)
    if "X" not in dataset or "y" not in dataset:
        raise KeyError("Dataset .npz must contain 'X' and 'y' arrays.")

    x_all = dataset["X"]
    y_all = squeeze_time_axis(dataset["y"])

    _, x_test, _, y_test = train_test_split(
        x_all,
        y_all,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    model = load_model(model_path, compile=False)
    predictions = squeeze_time_axis(model.predict(x_test, batch_size=args.batch_size, verbose=1))

    if predictions.shape != y_test.shape:
        raise ValueError(
            f"Prediction shape {predictions.shape} does not match truth shape {y_test.shape}."
        )

    n_samples, _, _, n_channels = predictions.shape
    if len(channel_names) != n_channels:
        channel_names = [f"channel_{index}" for index in range(n_channels)]

    overall_metrics = calculate_metrics(
        y_test.reshape(-1),
        predictions.reshape(-1),
        mean_absolute_error,
        mean_squared_error,
        r2_score,
    )

    ranked_indices = sorted(
        range(n_samples),
        key=lambda sample_index: mean_absolute_error(
            y_test[sample_index].reshape(-1),
            predictions[sample_index].reshape(-1),
        ),
    )

    exported_samples = []

    for rank, sample_index in enumerate(ranked_indices[: args.top_k], start=1):
        sample_directory_name = f"sample-{rank:02d}-idx-{sample_index:03d}"
        sample_directory = output_dir / sample_directory_name

        if sample_directory.exists():
            shutil.rmtree(sample_directory)
        sample_directory.mkdir(parents=True, exist_ok=True)

        sample_metrics = calculate_metrics(
            y_test[sample_index].reshape(-1),
            predictions[sample_index].reshape(-1),
            mean_absolute_error,
            mean_squared_error,
            r2_score,
        )

        channel_metrics = {}

        for channel_index, channel_name in enumerate(channel_names):
            channel_id = sanitize_name(channel_name)
            channel_directory = sample_directory / channel_id
            channel_directory.mkdir(parents=True, exist_ok=True)

            input_tminus2 = x_test[sample_index, 0, :, :, channel_index]
            input_tminus1 = x_test[sample_index, 1, :, :, channel_index]
            prediction = predictions[sample_index, :, :, channel_index]
            truth = y_test[sample_index, :, :, channel_index]
            absolute_error = np.abs(prediction - truth)

            data_min = float(min(input_tminus2.min(), input_tminus1.min(), prediction.min(), truth.min()))
            data_max = float(max(input_tminus2.max(), input_tminus1.max(), prediction.max(), truth.max()))
            if math.isclose(data_min, data_max):
                data_max = data_min + 1e-6

            save_heatmap(plt, input_tminus2, channel_directory / "input_t-2.png", "viridis", data_min, data_max)
            save_heatmap(plt, input_tminus1, channel_directory / "input_t-1.png", "viridis", data_min, data_max)
            save_heatmap(plt, prediction, channel_directory / "prediction.png", "viridis", data_min, data_max)
            save_heatmap(plt, truth, channel_directory / "ground_truth.png", "viridis", data_min, data_max)

            error_max = float(absolute_error.max())
            if math.isclose(error_max, 0.0):
                error_max = 1e-6
            save_heatmap(plt, absolute_error, channel_directory / "absolute_error.png", "magma", 0.0, error_max)

            channel_metrics[channel_id] = calculate_metrics(
                truth.reshape(-1),
                prediction.reshape(-1),
                mean_absolute_error,
                mean_squared_error,
                r2_score,
            )

        exported_samples.append(
            {
                "id": sample_directory_name,
                "label": f"Sample {sample_index}",
                "rank": rank,
                "sourceIndex": sample_index,
                "metrics": sample_metrics,
                "channelMetrics": channel_metrics,
                "sampleDirectory": f"/model-results/{args.run_id}/{sample_directory_name}",
            }
        )

    result_bundle = {
        "runId": args.run_id,
        "label": args.label or args.run_id,
        "featureSet": args.feature_set,
        "model": "convlstm",
        "generatedAt": timestamp_now(),
        "modelFile": str(model_path),
        "sourceDataset": str(dataset_path),
        "grid": {
            "height": int(predictions.shape[1]),
            "width": int(predictions.shape[2]),
        },
        "temporalWindowHours": int(x_test.shape[1] + 1),
        "preferredChannel": sanitize_name(channel_names[0]) if channel_names else None,
        "channels": [{"id": sanitize_name(name), "label": name} for name in channel_names],
        "sampleViews": SAMPLE_VIEWS,
        "errorFilename": "absolute_error.png",
        "summary": {
            "selectionRule": f"Top {min(args.top_k, n_samples)} test samples with the lowest overall MAE after ConvLSTM inference.",
            "totalTestSamples": int(n_samples),
            "exportedSamples": int(len(exported_samples)),
            "overallMetrics": overall_metrics,
        },
        "samples": exported_samples,
    }

    (output_dir / "results.json").write_text(json.dumps(result_bundle, indent=2), encoding="utf-8")
    update_manifest(output_dir.parent, args.run_id, args.feature_set, args.label or args.run_id)

    print(f"Export finished. Results written to {output_dir}")


def parse_channel_names(raw_names: str, feature_set: str) -> List[str]:
    if raw_names.strip():
        return [name.strip() for name in raw_names.split(",") if name.strip()]
    return FEATURE_SET_CHANNELS[feature_set]


def squeeze_time_axis(array):
    if array.ndim == 5 and array.shape[1] == 1:
        return array[:, 0]
    return array


def calculate_metrics(y_true_flat, y_pred_flat, mean_absolute_error, mean_squared_error, r2_score):
    import numpy as np

    mse = float(mean_squared_error(y_true_flat, y_pred_flat))
    metrics = {
        "mae": float(mean_absolute_error(y_true_flat, y_pred_flat)),
        "mse": mse,
        "rmse": float(math.sqrt(mse)),
        "r2": None,
        "correlation": None,
    }

    if y_true_flat.size > 1 and not math.isclose(float(y_true_flat.var()), 0.0):
        metrics["r2"] = float(r2_score(y_true_flat, y_pred_flat))

    if y_true_flat.size > 1:
        correlation_matrix = np.corrcoef(y_true_flat, y_pred_flat)
        metrics["correlation"] = float(correlation_matrix[0, 1])

    return metrics


def save_heatmap(plt, array, output_path: Path, cmap: str, vmin: float, vmax: float) -> None:
    figure = plt.figure(figsize=(4, 4))
    axis = figure.add_subplot(111)
    axis.imshow(array, cmap=cmap, vmin=vmin, vmax=vmax)
    axis.axis("off")
    figure.tight_layout(pad=0)
    figure.savefig(output_path, bbox_inches="tight", pad_inches=0)
    plt.close(figure)


def sanitize_name(name: str) -> str:
    sanitized = re.sub(r"[^a-zA-Z0-9._-]+", "-", name.strip())
    sanitized = sanitized.strip("-").lower()
    return sanitized or "channel"


def update_manifest(manifest_root: Path, run_id: str, feature_set: str, label: str) -> None:
    manifest_path = manifest_root / "manifest.json"

    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {"generatedAt": None, "runs": []}

    runs = [run for run in manifest.get("runs", []) if run.get("id") != run_id]
    runs.append(
        {
            "id": run_id,
            "label": label,
            "featureSet": feature_set,
            "model": "convlstm",
            "resultsPath": f"/model-results/{run_id}/results.json",
        }
    )
    runs.sort(key=lambda item: item["id"])

    manifest["generatedAt"] = timestamp_now()
    manifest["runs"] = runs
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def timestamp_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


if __name__ == "__main__":
    main()
