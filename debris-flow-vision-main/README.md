# Debris Flow Vision Frontend

## Run the frontend

```bash
npm install
npm run dev
```

## Export integration flow

The frontend reads exported result bundles from:

`public/model-results/manifest.json`

Each run then points to:

`public/model-results/<run-id>/results.json`

and per-sample heatmap images such as:

`public/model-results/<run-id>/sample-01-idx-000/2t/prediction.png`

## Recommended artifact layout

Keep the trained models and processed datasets outside `public/`:

`artifacts/datasets/debris_processed_33.npz`

`artifacts/models/convlstm_33feature_delta_model.keras`

`artifacts/models/convlstm_33feature_delta_stats.npz`

`artifacts/models/best_interesting_convlstm.keras`

`artifacts/models/best_interesting_convlstm_stats.npz`

## Export commands

Run the helper script from the repo root.

### Simple ConvLSTM

```bash
python scripts/export_convlstm_results.py ^
  --model-path artifacts/models/convlstm_33feature_delta_model.keras ^
  --stats-path artifacts/models/convlstm_33feature_delta_stats.npz ^
  --dataset-path artifacts/datasets/debris_processed_33.npz ^
  --feature-set feature-33 ^
  --run-id convlstm-33 ^
  --label "Simple ConvLSTM" ^
  --output-dir debris-flow-vision-main/public/model-results/convlstm-33
```

### Interesting ConvLSTM

```bash
python scripts/export_convlstm_results.py ^
  --model-path artifacts/models/best_interesting_convlstm.keras ^
  --stats-path artifacts/models/best_interesting_convlstm_stats.npz ^
  --dataset-path artifacts/datasets/debris_processed_33.npz ^
  --feature-set feature-33 ^
  --run-id interesting-convlstm-33 ^
  --label "Interesting ConvLSTM" ^
  --output-dir debris-flow-vision-main/public/model-results/interesting-convlstm-33
```

Use the paired stats file for both exports.

- The simple model uses delta-style stats with `mu`, `sigma`, and `delta_sigma`.
- The interesting model uses normalized next-frame stats with `mu` and `sigma`.
- The exporter now auto-detects the correct inference mode from the stats file.

## Model selector behavior

The dashboard now focuses on 33-feature ConvLSTM runs only.

After you export both runs, the sidebar model selector will show:

- `Simple ConvLSTM`
- `Interesting ConvLSTM`

The export script updates `public/model-results/manifest.json` automatically when you add or refresh a run.

## Dataset format expected by the exporter

The exporter expects a processed `.npz` file with:

- `X`: shape `(N, 2, H, W, C)`
- `y`: shape `(N, 1, H, W, C)` or `(N, H, W, C)`

This matches the reduced forecasting dataset used by the current frontend result bundles.
