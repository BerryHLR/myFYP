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
import tempfile
import zipfile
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
        def call(self, x, mask=None):
            return x[:, -1, ...]

        def compute_output_shape(self, input_shape):
            if len(input_shape) < 3:
                raise ValueError(f"LastTimeStep expects at least 3 dimensions, got {input_shape}")
            return (input_shape[0], *input_shape[2:])

        def get_config(self):
            return super().get_config()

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
    parser.add_argument(
        "--dataset-path",
        default="",
        help="Legacy path to .npz dataset containing X and y. Ignored when --test-x-path and --test-y-path are provided.",
    )
    parser.add_argument(
        "--test-x-path",
        default="",
        help="Path to preprocessed test_x.npy (supports channel-first N,2,C,H,W or channel-last N,2,H,W,C).",
    )
    parser.add_argument(
        "--test-y-path",
        default="",
        help="Path to preprocessed test_y.npy (supports channel-first N,C,H,W or channel-last N,H,W,C).",
    )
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
        "--lpips-mode",
        choices=["auto", "off", "required"],
        default="auto",
        help=(
            "LPIPS calculation mode. "
            "'auto' computes LPIPS only when torch+lpips are installed, "
            "'off' disables LPIPS, and 'required' fails when LPIPS is unavailable."
        ),
    )
    parser.add_argument(
        "--prediction-mode",
        choices=["auto", "standard", "delta", "normalized"],
        default="auto",
        help=(
            "Use 'delta' for residual models that predict T0 - T-1 and require "
            "mu/sigma/delta_sigma stats, or 'normalized' for models trained on normalized "
            "next-frame targets that require mu/sigma stats."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    model_path = Path(args.model_path).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    stats_path = resolve_stats_path(model_path, args.stats_path)
    model_name = args.model_name.strip().lower() or "model"

    channel_names = parse_channel_names(args.channel_names, args.feature_set)
    x_test, y_test, source_dataset = load_test_arrays(args)

    model = load_prediction_model(model_path)

    prediction_mode = determine_prediction_mode(args.prediction_mode, stats_path)
    stats_info = load_prediction_stats(stats_path, prediction_mode) if prediction_mode in {"delta", "normalized"} else None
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
    macro_metric_context = initialize_macro_metric_context(args.lpips_mode)
    summary_notes = [
        f"Baseline comparison uses {BASELINE_LABEL}.",
        "Micro metrics: MAE and RMSE.",
        "Macro metrics: SSIM and LPIPS averaged over all sample-channel maps.",
    ]
    if macro_metric_context.get("lpipsNote"):
        summary_notes.append(macro_metric_context["lpipsNote"])

    overall_micro_metrics = calculate_micro_metrics(
        y_test.reshape(-1),
        predictions.reshape(-1),
        mean_absolute_error,
        mean_squared_error,
        r2_score,
    )
    baseline_overall_micro_metrics = calculate_micro_metrics(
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
    overall_macro_values = new_macro_value_buckets()
    baseline_overall_macro_values = new_macro_value_buckets()

    for sample_index in range(n_samples):
        sample_micro_metrics = calculate_micro_metrics(
            y_test[sample_index].reshape(-1),
            predictions[sample_index].reshape(-1),
            mean_absolute_error,
            mean_squared_error,
            r2_score,
        )
        sample_baseline_micro_metrics = calculate_micro_metrics(
            y_test[sample_index].reshape(-1),
            baseline_predictions[sample_index].reshape(-1),
            mean_absolute_error,
            mean_squared_error,
            r2_score,
        )
        sample_macro_values = new_macro_value_buckets()
        sample_baseline_macro_values = new_macro_value_buckets()

        channel_metrics = {}
        channel_baseline_metrics = {}

        for channel_index, channel_name in enumerate(channel_names):
            channel_id = sanitize_name(channel_name)
            truth = y_test[sample_index, :, :, channel_index]
            prediction = predictions[sample_index, :, :, channel_index]
            baseline_prediction = baseline_predictions[sample_index, :, :, channel_index]

            channel_micro_metrics = calculate_micro_metrics(
                truth.reshape(-1),
                prediction.reshape(-1),
                mean_absolute_error,
                mean_squared_error,
                r2_score,
            )
            channel_macro_metrics = calculate_macro_metrics(
                truth,
                prediction,
                macro_metric_context,
            )
            channel_metrics[channel_id] = merge_metric_sets(
                channel_micro_metrics,
                channel_macro_metrics,
            )

            channel_baseline_micro_metrics = calculate_micro_metrics(
                truth.reshape(-1),
                baseline_prediction.reshape(-1),
                mean_absolute_error,
                mean_squared_error,
                r2_score,
            )
            channel_baseline_macro_metrics = calculate_macro_metrics(
                truth,
                baseline_prediction,
                macro_metric_context,
            )
            channel_baseline_metrics[channel_id] = merge_metric_sets(
                channel_baseline_micro_metrics,
                channel_baseline_macro_metrics,
            )

            collect_macro_metric(sample_macro_values, channel_macro_metrics)
            collect_macro_metric(sample_baseline_macro_values, channel_baseline_macro_metrics)
            collect_macro_metric(overall_macro_values, channel_macro_metrics)
            collect_macro_metric(baseline_overall_macro_values, channel_baseline_macro_metrics)

        sample_metrics = merge_metric_sets(
            sample_micro_metrics,
            aggregate_macro_metrics(sample_macro_values),
        )
        sample_baseline_metrics = merge_metric_sets(
            sample_baseline_micro_metrics,
            aggregate_macro_metrics(sample_baseline_macro_values),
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

    overall_metrics = merge_metric_sets(
        overall_micro_metrics,
        aggregate_macro_metrics(overall_macro_values),
    )
    baseline_overall_metrics = merge_metric_sets(
        baseline_overall_micro_metrics,
        aggregate_macro_metrics(baseline_overall_macro_values),
    )
    latest_lpips_note = macro_metric_context.get("lpipsNote")
    if latest_lpips_note and latest_lpips_note not in summary_notes:
        summary_notes.append(latest_lpips_note)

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
        "sourceDataset": source_dataset,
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
            "selectionRule": (
                f"Top {min(args.top_k, n_samples)} test samples with the lowest overall MAE "
                f"after {format_model_name(model_name)} inference."
            ),
            "totalTestSamples": int(n_samples),
            "exportedSamples": int(len(exported_samples)),
            "overallMetrics": overall_metrics,
            "baselineMetrics": baseline_overall_metrics,
            "notes": summary_notes,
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


def load_test_arrays(args):
    import numpy as np

    has_split_paths = bool(args.test_x_path.strip()) or bool(args.test_y_path.strip())
    if has_split_paths:
        if not (args.test_x_path.strip() and args.test_y_path.strip()):
            raise ValueError("Both --test-x-path and --test-y-path must be provided together.")
        x_test, y_test = load_test_arrays_from_split_files(
            Path(args.test_x_path).resolve(),
            Path(args.test_y_path).resolve(),
        )
        source_dataset = f"test_x={Path(args.test_x_path).resolve()} | test_y={Path(args.test_y_path).resolve()}"
        return x_test.astype(np.float32), y_test.astype(np.float32), source_dataset

    if not args.dataset_path.strip():
        raise ValueError("Provide either --dataset-path or both --test-x-path and --test-y-path.")

    from sklearn.model_selection import train_test_split

    dataset_path = Path(args.dataset_path).resolve()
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
    return x_test.astype(np.float32), y_test.astype(np.float32), str(dataset_path)


def load_test_arrays_from_split_files(test_x_path: Path, test_y_path: Path):
    import numpy as np

    if not test_x_path.exists():
        raise FileNotFoundError(f"test_x file not found: {test_x_path}")
    if not test_y_path.exists():
        raise FileNotFoundError(f"test_y file not found: {test_y_path}")

    x_raw = np.load(test_x_path, mmap_mode="r")
    y_raw = np.load(test_y_path, mmap_mode="r")

    x_test = ensure_x_channel_last(np.asarray(x_raw))
    y_test = ensure_y_channel_last(np.asarray(y_raw))

    if x_test.shape[0] != y_test.shape[0]:
        raise ValueError(
            f"test_x and test_y sample counts differ: {x_test.shape[0]} vs {y_test.shape[0]}"
        )
    if x_test.shape[2:] != y_test.shape[1:]:
        raise ValueError(
            f"Spatial/channel mismatch between x and y: x {x_test.shape}, y {y_test.shape}"
        )

    return x_test, y_test


def ensure_x_channel_last(x_array):
    import numpy as np

    if x_array.ndim != 5:
        raise ValueError(f"test_x must be 5D. Got shape {x_array.shape}")

    # N, T, C, H, W -> N, T, H, W, C
    if x_array.shape[2] in {19, 33, 69} and x_array.shape[3] == 320 and x_array.shape[4] == 320:
        return np.transpose(x_array, (0, 1, 3, 4, 2))

    # N, T, H, W, C
    if x_array.shape[2] == 320 and x_array.shape[3] == 320:
        return x_array

    raise ValueError(
        "Unsupported test_x shape. Expected N,T,C,H,W or N,T,H,W,C with H=W=320. "
        f"Got {x_array.shape}"
    )


def ensure_y_channel_last(y_array):
    import numpy as np

    # N, 1, C, H, W -> N, H, W, C
    if y_array.ndim == 5 and y_array.shape[1] == 1 and y_array.shape[2] in {19, 33, 69}:
        return np.transpose(y_array[:, 0], (0, 2, 3, 1))

    # N, C, H, W -> N, H, W, C
    if y_array.ndim == 4 and y_array.shape[1] in {19, 33, 69} and y_array.shape[2] == 320 and y_array.shape[3] == 320:
        return np.transpose(y_array, (0, 2, 3, 1))

    # N, H, W, C
    if y_array.ndim == 4 and y_array.shape[1] == 320 and y_array.shape[2] == 320:
        return y_array

    raise ValueError(
        "Unsupported test_y shape. Expected N,C,H,W or N,H,W,C (or N,1,C,H,W). "
        f"Got {y_array.shape}"
    )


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
            try:
                return load_model_with_lambda_replacement(model_path, custom_objects)
            except Exception as fallback_error:
                raise RuntimeError(
                    "Failed to load the saved model because it contains a serialized Lambda layer from a different "
                    "Python version. The exporter also tried replacing known last-timestep Lambda layers with a "
                    "safe custom layer, but that fallback still failed. Re-save the model without Lambda layers, "
                    "or export results from the same Python runtime that created the checkpoint. "
                    f"Fallback error: {fallback_error}"
                ) from error

        if "Lambda" in message:
            try:
                return load_model_with_lambda_replacement(model_path, custom_objects)
            except Exception:
                pass

        raise RuntimeError(
            f"Failed to load {model_path.name}. If this is a custom Keras model, make sure the `.keras` file "
            "was saved completely and does not rely on unsupported custom Lambda serialization."
        ) from error


def load_model_with_lambda_replacement(model_path: Path, custom_objects):
    from tensorflow.keras.models import model_from_json

    with zipfile.ZipFile(model_path) as archive:
        config = json.loads(archive.read("config.json"))
        replaced_count = replace_last_timestep_lambdas(config)

        if replaced_count == 0:
            raise RuntimeError(
                f"No supported Lambda layers were found in {model_path.name} for automatic replacement."
            )

        config["compile_config"] = None
        model = model_from_json(json.dumps(config), custom_objects=custom_objects)

        with tempfile.TemporaryDirectory() as temp_dir:
            weights_path = Path(temp_dir) / "model.weights.h5"
            with archive.open("model.weights.h5") as source, open(weights_path, "wb") as destination:
                destination.write(source.read())
            model.load_weights(weights_path)

    return model


def replace_last_timestep_lambdas(config: dict) -> int:
    layers = config.get("config", {}).get("layers", [])
    replaced_count = 0

    for layer in layers:
        if not is_last_timestep_lambda_layer(layer):
            continue

        original_config = layer.get("config", {})
        layer["module"] = None
        layer["class_name"] = "LastTimeStep"
        layer["registered_name"] = "Custom>LastTimeStep"
        layer["config"] = {
            "name": original_config.get("name", "last_time_step"),
            "trainable": original_config.get("trainable", True),
            "dtype": original_config.get("dtype", "float32"),
        }
        replaced_count += 1

    return replaced_count


def is_last_timestep_lambda_layer(layer: dict) -> bool:
    if layer.get("class_name") != "Lambda":
        return False

    name = str(layer.get("name", "")).strip().lower()
    if name in {"last_frame", "skip1_last", "skip2_last"}:
        return True

    build_shape = layer.get("build_config", {}).get("input_shape")
    return (
        (name.endswith("_last") or "last" in name) and
        isinstance(build_shape, list) and
        len(build_shape) >= 3
    )


def determine_prediction_mode(raw_mode: str, stats_path: Path | None) -> str:
    if raw_mode != "auto":
        return raw_mode
    if not stats_path:
        return "standard"

    stats = np_load_file(stats_path)
    stats_keys = set(stats.files)

    if {"mu", "sigma", "delta_sigma"} <= stats_keys:
        return "delta"

    if {"mu", "sigma"} <= stats_keys:
        return "normalized"

    return "standard"


def load_prediction_stats(stats_path: Path | None, prediction_mode: str):
    if not stats_path:
        raise ValueError(f"{prediction_mode.title()} prediction mode requires a stats .npz file.")

    stats = np_load_file(stats_path)
    required_keys = {"mu", "sigma"} if prediction_mode == "normalized" else {"mu", "sigma", "delta_sigma"}
    missing = sorted(required_keys - set(stats.files))
    if missing:
        raise KeyError(f"Stats file {stats_path} is missing required arrays: {', '.join(missing)}")

    stats_info = {
        "mu": stats["mu"],
        "sigma": stats["sigma"],
    }

    if prediction_mode == "delta":
        stats_info["delta_sigma"] = stats["delta_sigma"]

    return stats_info


def run_predictions(model, x_test, batch_size: int, prediction_mode: str, stats_info):
    import numpy as np

    if prediction_mode == "standard":
        return squeeze_time_axis(model.predict(x_test, batch_size=batch_size, verbose=1))

    mu = stats_info["mu"]
    sigma = stats_info["sigma"]
    mu_frame = squeeze_time_axis(mu)
    sigma_frame = squeeze_time_axis(sigma)

    if prediction_mode == "normalized":
        normalized_predictions = model.predict((x_test - mu) / sigma, batch_size=batch_size, verbose=1)
        return (squeeze_time_axis(normalized_predictions) * sigma_frame + mu_frame).astype(np.float32)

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


def np_load_file(path: Path):
    import numpy as np

    return np.load(path)


def squeeze_time_axis(array):
    if array.ndim == 5 and array.shape[1] == 1:
        return array[:, 0]
    return array


def calculate_micro_metrics(y_true_flat, y_pred_flat, mean_absolute_error, mean_squared_error, r2_score):
    import numpy as np

    mse = float(mean_squared_error(y_true_flat, y_pred_flat))
    metrics = {
        "mae": float(mean_absolute_error(y_true_flat, y_pred_flat)),
        "mse": mse,
        "rmse": float(math.sqrt(mse)),
        "r2": None,
        "correlation": None,
        "ssim": None,
        "lpips": None,
    }

    if y_true_flat.size > 1 and not math.isclose(float(y_true_flat.var()), 0.0):
        metrics["r2"] = float(r2_score(y_true_flat, y_pred_flat))

    if y_true_flat.size > 1:
        correlation_matrix = np.corrcoef(y_true_flat, y_pred_flat)
        metrics["correlation"] = float(correlation_matrix[0, 1])

    return metrics


def initialize_macro_metric_context(lpips_mode: str):
    import tensorflow as tf

    context = {
        "tf": tf,
        "lpipsMode": lpips_mode,
        "lpipsEnabled": False,
        "lpipsModel": None,
        "lpipsTorch": None,
        "lpipsDevice": None,
        "lpipsNote": None,
    }

    if lpips_mode == "off":
        context["lpipsNote"] = "LPIPS disabled by --lpips-mode=off."
        return context

    try:
        import torch
        import lpips

        device = "cuda" if torch.cuda.is_available() else "cpu"
        lpips_model = lpips.LPIPS(net="alex").to(device)
        lpips_model.eval()

        for parameter in lpips_model.parameters():
            parameter.requires_grad_(False)

        context.update({
            "lpipsEnabled": True,
            "lpipsModel": lpips_model,
            "lpipsTorch": torch,
            "lpipsDevice": device,
            "lpipsNote": f"LPIPS enabled (net=alex, device={device}).",
        })
        return context
    except Exception as error:
        if lpips_mode == "required":
            raise RuntimeError(
                "LPIPS metric was requested (--lpips-mode=required), but torch/lpips could not be loaded. "
                "Install dependencies first, for example: pip install torch lpips"
            ) from error

        context["lpipsNote"] = (
            "LPIPS unavailable (install torch+lpips to enable it automatically): "
            f"{type(error).__name__}."
        )
        return context


def calculate_macro_metrics(y_true_map, y_pred_map, macro_metric_context):
    ssim_value = compute_ssim_score(y_true_map, y_pred_map, macro_metric_context["tf"])
    lpips_value = compute_lpips_score(y_true_map, y_pred_map, macro_metric_context)
    return {
        "ssim": ssim_value,
        "lpips": lpips_value,
    }


def new_macro_value_buckets():
    return {
        "ssim": [],
        "lpips": [],
    }


def collect_macro_metric(metric_buckets, metric_values):
    for key in metric_buckets.keys():
        value = metric_values.get(key)
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            metric_buckets[key].append(float(value))


def aggregate_macro_metrics(metric_buckets):
    aggregated = {}
    for key, values in metric_buckets.items():
        aggregated[key] = float(sum(values) / len(values)) if values else None
    return aggregated


def merge_metric_sets(micro_metrics, macro_metrics):
    merged = dict(micro_metrics)
    merged["ssim"] = macro_metrics.get("ssim")
    merged["lpips"] = macro_metrics.get("lpips")
    return merged


def compute_ssim_score(y_true_map, y_pred_map, tf_module):
    import numpy as np

    y_true_norm, y_pred_norm = normalize_pair_to_unit_range(y_true_map, y_pred_map)
    y_true_tensor = tf_module.convert_to_tensor(y_true_norm[None, :, :, None], dtype=tf_module.float32)
    y_pred_tensor = tf_module.convert_to_tensor(y_pred_norm[None, :, :, None], dtype=tf_module.float32)
    score = tf_module.image.ssim(y_true_tensor, y_pred_tensor, max_val=1.0)
    score_value = float(score.numpy()[0])
    if not math.isfinite(score_value):
        return None
    return score_value


def compute_lpips_score(y_true_map, y_pred_map, macro_metric_context):
    import numpy as np

    if not macro_metric_context.get("lpipsEnabled"):
        return None

    torch_module = macro_metric_context["lpipsTorch"]
    lpips_model = macro_metric_context["lpipsModel"]
    lpips_device = macro_metric_context["lpipsDevice"]

    y_true_norm, y_pred_norm = normalize_pair_to_unit_range(y_true_map, y_pred_map)
    y_true_lpips = (y_true_norm * 2.0) - 1.0
    y_pred_lpips = (y_pred_norm * 2.0) - 1.0

    y_true_rgb = np.repeat(y_true_lpips[None, :, :], repeats=3, axis=0)
    y_pred_rgb = np.repeat(y_pred_lpips[None, :, :], repeats=3, axis=0)

    y_true_tensor = torch_module.from_numpy(y_true_rgb).unsqueeze(0).to(lpips_device, dtype=torch_module.float32)
    y_pred_tensor = torch_module.from_numpy(y_pred_rgb).unsqueeze(0).to(lpips_device, dtype=torch_module.float32)

    try:
        with torch_module.no_grad():
            score = lpips_model(y_true_tensor, y_pred_tensor)
        score_value = float(score.item())
        if not math.isfinite(score_value):
            return None
        return score_value
    except Exception as error:
        macro_metric_context["lpipsEnabled"] = False
        macro_metric_context["lpipsModel"] = None
        macro_metric_context["lpipsNote"] = (
            "LPIPS disabled due to runtime error: "
            f"{type(error).__name__}."
        )
        return None


def normalize_pair_to_unit_range(y_true_map, y_pred_map):
    import numpy as np

    y_true_array = np.asarray(y_true_map, dtype=np.float32)
    y_pred_array = np.asarray(y_pred_map, dtype=np.float32)

    shared_min = float(min(y_true_array.min(), y_pred_array.min()))
    shared_max = float(max(y_true_array.max(), y_pred_array.max()))

    if math.isclose(shared_min, shared_max):
        return np.zeros_like(y_true_array), np.zeros_like(y_pred_array)

    denominator = max(shared_max - shared_min, 1e-6)
    y_true_norm = (y_true_array - shared_min) / denominator
    y_pred_norm = (y_pred_array - shared_min) / denominator
    return y_true_norm, y_pred_norm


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
