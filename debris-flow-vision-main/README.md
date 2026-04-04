# Debris Flow Vision Frontend

## Run the frontend

```bash
npm install
npm run dev
```

## ConvLSTM integration flow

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
  --model-path artifacts/models/convlstm_33feature_model.h5 ^
  --dataset-path artifacts/datasets/debris_processed_33.npz ^
  --feature-set feature-33 ^
  --run-id convlstm-33 ^
  --label "33 Features" ^
  --output-dir debris-flow-vision-main/public/model-results/convlstm-33
```

## Dataset format expected by the exporter

The exporter expects a processed `.npz` file with:

- `X`: shape `(N, 2, H, W, C)`
- `y`: shape `(N, 1, H, W, C)` or `(N, H, W, C)`

This matches the notebook's reduced dataset flow after preprocessing and before prediction export.
