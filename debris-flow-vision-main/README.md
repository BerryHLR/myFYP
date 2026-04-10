# Debris Flow Vision Frontend

## Run the frontend

```bash
npm install
npm run dev
```

## Export integration flow

The frontend no longer uses generated fake heatmaps. It now reads exported result bundles from:

`public/model-results/manifest.json`

Each run then points to:

`public/model-results/<run-id>/results.json`

and per-sample heatmap images such as:

`public/model-results/<run-id>/sample-01-idx-000/2t/prediction.png`

## Recommended artifact layout

Keep the trained models and processed datasets outside `public/`:

`artifacts/models/convlstm_19feature_model.h5`

`artifacts/models/convlstm_33feature_model.h5`

`artifacts/models/convlstm_33feature_delta_model.keras`

`artifacts/models/convlstm_33feature_delta_stats.npz`

`artifacts/datasets/debris_processed_19.npz`

`artifacts/datasets/debris_processed_33.npz`

Then export the frontend bundle with the helper script from the repo root:

```bash
python scripts/export_convlstm_results.py ^
  --model-path artifacts/models/convlstm_19feature_model.h5 ^
  --dataset-path artifacts/datasets/debris_processed_19.npz ^
  --feature-set feature-19 ^
  --run-id convlstm-19 ^
  --label "19 Features" ^
  --output-dir debris-flow-vision-main/public/model-results/convlstm-19
```

```bash
python scripts/export_convlstm_results.py ^
  --model-path artifacts/models/convlstm_33feature_delta_model.keras ^
  --stats-path artifacts/models/convlstm_33feature_delta_stats.npz ^
  --dataset-path artifacts/datasets/debris_processed_33.npz ^
  --feature-set feature-33 ^
  --run-id convlstm-33 ^
  --label "33 Features" ^
  --output-dir debris-flow-vision-main/public/model-results/convlstm-33
```

```bash
python scripts/export_convlstm_results.py ^
  --model-path artifacts/models/best_transformer_delta_model.keras ^
  --stats-path artifacts/models/best_delta_stats.npz ^
  --dataset-path artifacts/datasets/debris_processed_33.npz ^
  --feature-set feature-33 ^
  --run-id transformer-33 ^
  --label "33 Features Transformer" ^
  --model-name transformer ^
  --output-dir debris-flow-vision-main/public/model-results/transformer-33
```

Use the paired stats file when exporting any delta model so the script can normalize inputs and denormalize residual predictions correctly.

## Model selector behavior

The dashboard now supports multiple exported runs for the same feature set.

Example:

- `feature-33` + `ConvLSTM`
- `feature-33` + `Transformer`

After you export a new run, the script updates `public/model-results/manifest.json` automatically and the model becomes selectable in the sidebar.

## Transformer checkpoint note

The current workspace copy of `artifacts/models/best_transformer_delta_model.keras` is incomplete at about `27 KB`, so it cannot be exported yet.

Before running the transformer export:

- Replace that file with the full `.keras` checkpoint that includes weights.
- If the checkpoint was saved with a custom `Lambda` layer in another Python runtime, re-save it without `Lambda` or export it from the same Python version that created it.

## Dataset format expected by the exporter

The exporter expects a processed `.npz` file with:

- `X`: shape `(N, 2, H, W, C)`
- `y`: shape `(N, 1, H, W, C)` or `(N, H, W, C)`

This matches the notebook's reduced dataset flow after preprocessing and before prediction export.
