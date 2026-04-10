#!/usr/bin/env python3
"""
Export model predictions, metrics, and heatmap images into the frontend's
public/model-results directory.
"""

from __future__ import annotations

import argparse
import json
import math
import re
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

BASELINE_LABEL = "T-1 Persistence Baseline"


def register_custom_layers():
    import tensorflow as tf

    @tf.keras.utils.register_keras_serializable()
    class PositionalEmbedding(tf.keras.layers.Layer):
        def __init__(self, max_len, d_model, **kwargs):
            super().__init__(**kwargs)
            self.max_len = max_len
            self.d_model = d_model

        def build(self, input_shape):
            self.pos_emb = self.add_weight(
                name="pos_emb",
                shape=(1, self.max_len, self.d_model),
                initializer="random_normal",
                trainable=True,
            )
            super().build(input_shape)

        def call(self, x):
            seq_len = tf.shape(x)[1]
            return x + self.pos_emb[:, :seq_len, :]

        def get_config(self):
            config = super().get_config()
            config.update({
                "max_len": self.max_len,
                "d_model": self.d_model,
            })
            return config

    @tf.keras.utils.register_keras_serializable()
    class LastTimeStep(tf.keras.layers.Layer):
        def call(self, x):
            return x[:, -1, :]

    return {
        "PositionalEmbedding": PositionalEmbedding,
        "Custom>PositionalEmbedding": PositionalEmbedding,
        "LastTimeStep": LastTimeStep,
        "Custom>LastTimeStep": LastTimeStep,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export model results to the frontend bundle format.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--stats-path", default="")
    parser.add_argument("--dataset-path", required=True)
    parser.add_argument("--feature-set", required=True, choices=sorted(FEATURE_SET_CHANNELS.keys()))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--label", default="")
    parser.add_argument(
        "--model-name",
        default="convlstm",
        help="Model architecture label stored in the exported bundle and frontend manifest.",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--channel-names", default="")
    parser.add_argument(
        "--prediction-mode",
        choices=["auto", "standard", "delta"],
        default="auto",
        help="Use 'delta' for residual models that predict T0 - T-1 and require saved normalization stats.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import train_test_split
    model_path = Path(args.model_path).resolve()
    dataset_path = Path(args.dataset_path).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    stats_path = resolve_stats_path(model_path, args.stats_path)
    model_name = args.model_name.strip().lower() or "model"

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

    model = load_prediction_model(model_path)

    prediction_mode = determine_prediction_mode(args.prediction_mode, stats_path)
    stats_info = load_prediction_stats(stats_path) if prediction_mode == "delta" else None
    predictions = run_predictions(
        model,
        x_test,
        args.batch_size,
        prediction_mode,
        stats_info,
    )

    if predictions.shape != y_test.shape:
        raise ValueError(
            f"Prediction shape {predictions.shape} does not match truth shape {y_test.shape}."
        )

    n_samples, _, _, n_channels = predictions.shape
    if len(channel_names) != n_channels:
        channel_names = [f"channel_{index}" for index in range(n_channels)]

    baseline_predictions = x_test[:, -1]

    overall_metrics = calculate_metrics(
        y_test.reshape(-1),
        predictions.reshape(-1),
        mean_absolute_error,
        mean_squared_error,
        r2_score,
    )
    baseline_overall_metrics = calculate_metrics(
        y_test.reshape(-1),
        baseline_predictions.reshape(-1),
        mean_absolute_error,
        mean_squared_error,
        r2_score,
    )

    channel_error_max = {}
    for channel_index, channel_name in enumerate(channel_names):
        channel_id = sanitize_name(channel_name)
        prediction_error_max = float(np.abs(predictions[:, :, :, channel_index] - y_test[:, :, :, channel_index]).max())
        baseline_error_max = float(np.abs(baseline_predictions[:, :, :, channel_index] - y_test[:, :, :, channel_index]).max())
        shared_error_max = max(prediction_error_max, baseline_error_max)
        if math.isclose(shared_error_max, 0.0):
            shared_error_max = 1e-6
        channel_error_max[channel_id] = shared_error_max

    ranked_indices = sorted(
        range(n_samples),
        key=lambda sample_index: mean_absolute_error(
            y_test[sample_index].reshape(-1),
            predictions[sample_index].reshape(-1),
        ),
    )
    ranks_by_index = {sample_index: rank for rank, sample_index in enumerate(ranked_indices, start=1)}

    distribution_samples = []
    metrics_by_sample = {}
    baseline_metrics_by_sample = {}
    channel_metrics_by_sample = {}
    channel_baseline_metrics_by_sample = {}

    for sample_index in range(n_samples):
        sample_metrics = calculate_metrics(
            y_test[sample_index].reshape(-1),
            predictions[sample_index].reshape(-1),
            mean_absolute_error,
            mean_squared_error,
            r2_score,
        )
        sample_baseline_metrics = calculate_metrics(
            y_test[sample_index].reshape(-1),
            baseline_predictions[sample_index].reshape(-1),
            mean_absolute_error,
            mean_squared_error,
            r2_score,
        )

        channel_metrics = {}
        channel_baseline_metrics = {}

        for channel_index, channel_name in enumerate(channel_names):
            channel_id = sanitize_name(channel_name)
            truth = y_test[sample_index, :, :, channel_index]
            prediction = predictions[sample_index, :, :, channel_index]
            baseline_prediction = baseline_predictions[sample_index, :, :, channel_index]

            channel_metrics[channel_id] = calculate_metrics(
                truth.reshape(-1),
                prediction.reshape(-1),
                mean_absolute_error,
                mean_squared_error,
                r2_score,
            )
            channel_baseline_metrics[channel_id] = calculate_metrics(
                truth.reshape(-1),
                baseline_prediction.reshape(-1),
                mean_absolute_error,
                mean_squared_error,
                r2_score,
            )

        metrics_by_sample[sample_index] = sample_metrics
        baseline_metrics_by_sample[sample_index] = sample_baseline_metrics
        channel_metrics_by_sample[sample_index] = channel_metrics
        channel_baseline_metrics_by_sample[sample_index] = channel_baseline_metrics
        distribution_samples.append(
            {
                "id": f"sample-idx-{sample_index:03d}",
                "label": f"Sample {sample_index}",
                "rank": int(ranks_by_index[sample_index]),
                "sourceIndex": sample_index,
                "metrics": sample_metrics,
                "baselineMetrics": sample_baseline_metrics,
                "channelMetrics": channel_metrics,
                "channelBaselineMetrics": channel_baseline_metrics,
            }
        )

    exported_samples = []

    for rank, sample_index in enumerate(ranked_indices[: args.top_k], start=1):
        sample_directory_name = f"sample-{rank:02d}-idx-{sample_index:03d}"
        sample_directory = output_dir / sample_directory_name

        sample_directory.mkdir(parents=True, exist_ok=True)

        sample_metrics = metrics_by_sample[sample_index]
        sample_baseline_metrics = baseline_metrics_by_sample[sample_index]
        channel_metrics = channel_metrics_by_sample[sample_index]
        channel_baseline_metrics = channel_baseline_metrics_by_sample[sample_index]
        channel_scales = {}

        for channel_index, channel_name in enumerate(channel_names):
            channel_id = sanitize_name(channel_name)
            channel_directory = sample_directory / channel_id
            channel_directory.mkdir(parents=True, exist_ok=True)

            input_tminus2 = x_test[sample_index, 0, :, :, channel_index]
            input_tminus1 = x_test[sample_index, 1, :, :, channel_index]
            baseline_prediction = baseline_predictions[sample_index, :, :, channel_index]
            prediction = predictions[sample_index, :, :, channel_index]
            truth = y_test[sample_index, :, :, channel_index]
            absolute_error = np.abs(prediction - truth)
            baseline_absolute_error = np.abs(baseline_prediction - truth)

            input_min, input_max = get_value_range(input_tminus2, input_tminus1)
            output_min, output_max = get_value_range(prediction, truth)
            shared_error_max = channel_error_max[channel_id]

            save_heatmap(plt, input_tminus2, channel_directory / "input_t-2.png", "viridis", input_min, input_max)
            save_heatmap(plt, input_tminus1, channel_directory / "input_t-1.png", "viridis", input_min, input_max)
            save_heatmap(plt, prediction, channel_directory / "prediction.png", "viridis", output_min, output_max)
            save_heatmap(plt, truth, channel_directory / "ground_truth.png", "viridis", output_min, output_max)
            save_heatmap(plt, absolute_error, channel_directory / "absolute_error.png", "cividis", 0.0, shared_error_max)
            save_heatmap(plt, baseline_absolute_error, channel_directory / "baseline_error.png", "cividis", 0.0, shared_error_max)

            channel_scales[channel_id] = {
                "input": {"min": input_min, "max": input_max, "cmap": "viridis", "label": "Input value"},
                "output": {"min": output_min, "max": output_max, "cmap": "viridis", "label": "Forecast value"},
                "predictionError": {"min": 0.0, "max": shared_error_max, "cmap": "cividis", "label": "Abs error"},
                "baselineError": {"min": 0.0, "max": shared_error_max, "cmap": "cividis", "label": "Abs error"},
            }

        exported_samples.append(
            {
                "id": sample_directory_name,
                "label": f"Sample {sample_index}",
                "rank": rank,
                "sourceIndex": sample_index,
                "metrics": sample_metrics,
                "baselineMetrics": sample_baseline_metrics,
                "channelMetrics": channel_metrics,
                "channelBaselineMetrics": channel_baseline_metrics,
                "channelScales": channel_scales,
                "sampleDirectory": f"/model-results/{args.run_id}/{sample_directory_name}",
            }
        )

    result_bundle = {
        "runId": args.run_id,
        "label": args.label or args.run_id,
        "featureSet": args.feature_set,
        "model": model_name,
        "generatedAt": timestamp_now(),
        "modelFile": str(model_path),
        "statsFile": str(stats_path) if stats_path else None,
        "predictionMode": prediction_mode,
        "sourceDataset": str(dataset_path),
        "grid": {
            "height": int(predictions.shape[1]),
            "width": int(predictions.shape[2]),
        },
        "temporalWindowHours": int(x_test.shape[1] + 1),
        "preferredChannel": sanitize_name(channel_names[0]) if channel_names else None,
        "channels": [{"id": sanitize_name(name), "label": name} for name in channel_names],
        "sampleViews": SAMPLE_VIEWS,
        "baselineLabel": BASELINE_LABEL,
        "errorFilename": "absolute_error.png",
        "baselineErrorFilename": "baseline_error.png",
        "summary": {
            "selectionRule": f"Top {min(args.top_k, n_samples)} test samples with the lowest overall MAE after {format_model_name(model_name)} inference.",
            "totalTestSamples": int(n_samples),
            "exportedSamples": int(len(exported_samples)),
            "overallMetrics": overall_metrics,
            "baselineMetrics": baseline_overall_metrics,
            "notes": [f"Baseline comparison uses {BASELINE_LABEL}."],
        },
        "samples": exported_samples,
        "distributionSamples": distribution_samples,
    }

    (output_dir / "results.json").write_text(json.dumps(result_bundle, indent=2), encoding="utf-8")
    update_manifest(
        output_dir.parent,
        args.run_id,
        args.feature_set,
        args.label or args.run_id,
        model_name,
    )

    print(f"Export finished. Results written to {output_dir}")


def parse_channel_names(raw_names: str, feature_set: str) -> List[str]:
    if raw_names.strip():
        return [name.strip() for name in raw_names.split(",") if name.strip()]
    return FEATURE_SET_CHANNELS[feature_set]


def resolve_stats_path(model_path: Path, raw_stats_path: str) -> Path | None:
    if raw_stats_path.strip():
        return Path(raw_stats_path).resolve()

    sibling_candidate = model_path.with_name(model_path.stem.replace("_model", "_stats") + ".npz")
    if sibling_candidate.exists():
        return sibling_candidate

    return None


def load_prediction_model(model_path: Path):
    from tensorflow.keras.models import load_model

    custom_objects = register_custom_layers()

    try:
        return load_model(
            model_path,
            compile=False,
            custom_objects=custom_objects,
            safe_mode=False,
        )
    except Exception as error:
        model_size = model_path.stat().st_size if model_path.exists() else 0
        message = str(error)

        if model_size < 100_000:
            raise RuntimeError(
                f"Failed to load {model_path.name}. The file is only {model_size} bytes, which is far too small "
                "for a trained Keras checkpoint and usually means the save or download was incomplete. "
                "Replace it with a full `.keras` export that includes weights."
            ) from error

        if "bad marshal data" in message or "unknown opcode" in message:
            raise RuntimeError(
                "Failed to load the saved model because it contains a serialized Lambda layer from a different "
                "Python version. Re-save the model without Lambda layers, or export results from the same "
                "Python runtime that created the checkpoint."
            ) from error

        raise RuntimeError(
            f"Failed to load {model_path.name}. If this is a custom transformer model, make sure the `.keras` file "
            "was saved completely and does not rely on unsupported custom Lambda serialization."
        ) from error


def determine_prediction_mode(raw_mode: str, stats_path: Path | None) -> str:
    if raw_mode != "auto":
        return raw_mode
    return "delta" if stats_path else "standard"


def load_prediction_stats(stats_path: Path | None):
    import numpy as np

    if not stats_path:
        raise ValueError("Delta prediction mode requires a stats .npz file.")

    stats = np.load(stats_path)
    required_keys = {"mu", "sigma", "delta_sigma"}
    missing = sorted(required_keys - set(stats.files))
    if missing:
        raise KeyError(f"Stats file {stats_path} is missing required arrays: {', '.join(missing)}")

    return {
        "mu": stats["mu"],
        "sigma": stats["sigma"],
        "delta_sigma": stats["delta_sigma"],
    }


def run_predictions(model, x_test, batch_size: int, prediction_mode: str, stats_info):
    import numpy as np

    if prediction_mode == "standard":
        return squeeze_time_axis(model.predict(x_test, batch_size=batch_size, verbose=1))

    mu = stats_info["mu"]
    sigma = stats_info["sigma"]
    delta_sigma = stats_info["delta_sigma"]

    predictions = []
    total_batches = math.ceil(len(x_test) / batch_size)

    for batch_index, start in enumerate(range(0, len(x_test), batch_size), start=1):
        end = start + batch_size
        xb = x_test[start:end]
        xb_normalized = (xb - mu) / sigma
        delta_prediction = model.predict(xb_normalized, batch_size=len(xb), verbose=0)
        predictions.append((xb[:, -1] + (delta_prediction * delta_sigma)).astype(np.float32))
        print(f"Delta inference batch {batch_index}/{total_batches}")

    return squeeze_time_axis(np.concatenate(predictions, axis=0))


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


def get_value_range(*arrays) -> tuple[float, float]:
    data_min = float(min(array.min() for array in arrays))
    data_max = float(max(array.max() for array in arrays))
    if math.isclose(data_min, data_max):
        data_max = data_min + 1e-6
    return data_min, data_max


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


def format_model_name(model_name: str) -> str:
    return model_name.replace("-", " ").replace("_", " ").title()


def update_manifest(
    manifest_root: Path,
    run_id: str,
    feature_set: str,
    label: str,
    model_name: str,
) -> None:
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
            "model": model_name,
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
