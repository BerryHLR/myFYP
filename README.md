# Debris Flow Project

This project has two main parts:

- `debris-flow-vision-main/` - the website
- `artifacts/` - local datasets and model files

## Important folders

- Website: `debris-flow-vision-main/`
- Datasets: `artifacts/datasets/`
- Models: `artifacts/models/`
- Exported website results: `debris-flow-vision-main/public/model-results/`
- Export script: `scripts/export_convlstm_results.py`

## Dataset files

Put the dataset files inside:

```text
artifacts/datasets/
```

The expected dataset filenames are:

```text
debris_processed_19.npz
debris_processed_33.npz
```

The expected model filenames are(already exist):

```text
convlstm_19feature_model.h5
convlstm_33feature_model.h5
convlstm_33feature_delta_model.keras
convlstm_33feature_delta_stats.npz
best_transformer_delta_model.keras
best_transformer_delta_stats.npz
```

## Start the website

Open PowerShell in the project root, then run:

```powershell
cd debris-flow-vision-main
npm install
npm run dev
```

Then open:

```text
http://localhost:8080
```

Notes:

- `npm install` is mainly needed the first time, or after dependencies change.
- The website reads exported result files from `debris-flow-vision-main/public/model-results/`.
- The model picker can show multiple exported runs for the same feature set, such as `ConvLSTM` and `Transformer` for `feature-33`.
- If those exported result files already exist, you can run the website without reprocessing the datasets.

## Quick start next time

If everything is already installed, you usually only need:

```powershell
cd debris-flow-vision-main
npm run dev
```

## If you want to export results again

Run these commands from the project root.

### 19-feature export

```powershell
python scripts/export_convlstm_results.py `
  --model-path artifacts/models/convlstm_19feature_model.h5 `
  --dataset-path artifacts/datasets/debris_processed_19.npz `
  --feature-set feature-19 `
  --run-id convlstm-19 `
  --label "19 Features" `
  --output-dir debris-flow-vision-main/public/model-results/convlstm-19
```

### 33-feature export

```powershell
python scripts/export_convlstm_results.py `
  --model-path artifacts/models/convlstm_33feature_delta_model.keras `
  --stats-path artifacts/models/convlstm_33feature_delta_stats.npz `
  --dataset-path artifacts/datasets/debris_processed_33.npz `
  --feature-set feature-33 `
  --run-id convlstm-33 `
  --label "33 Features" `
  --output-dir debris-flow-vision-main/public/model-results/convlstm-33
```

### 33-feature transformer export

```powershell
python scripts/export_convlstm_results.py `
  --model-path artifacts/models/best_transformer_delta_model.keras `
  --stats-path artifacts/models/best_delta_stats.npz `
  --dataset-path artifacts/datasets/debris_processed_33.npz `
  --feature-set feature-33 `
  --run-id transformer-33 `
  --label "33 Features Transformer" `
  --model-name transformer `
  --output-dir debris-flow-vision-main/public/model-results/transformer-33
```

Notes:

- Use `convlstm_33feature_delta_model.keras` for the newer residual/delta model.
- Its paired stats file `convlstm_33feature_delta_stats.npz` is required so export can normalize inputs and convert predicted deltas back to real values.
- The older `convlstm_33feature_model.h5` file is a legacy model path and may not reflect your current best 33-feature model.
- In this repo, `artifacts/models/best_delta_stats.npz` matches the current 33-feature delta stats exactly, so it can be used for the transformer export unless you later save a dedicated `best_transformer_delta_stats.npz`.

## Transformer run first

If you want to test the transformer result first and view it in the website:

1. Make sure `artifacts/models/best_transformer_delta_model.keras` is a complete Keras checkpoint with weights.
2. Run the transformer export command above from the project root.
3. Start the frontend with `npm run dev` inside `debris-flow-vision-main/`.
4. Open `http://localhost:8080` and choose:
   `Feature Set = Features 33`
   `Model Architecture = Transformer`

Important:

- The current `artifacts/models/best_transformer_delta_model.keras` in this workspace is only about `27 KB`, which is too small to contain real model weights. That file cannot be exported yet.
- Replace it with the full `.keras` file from Kaggle or re-save the transformer checkpoint locally before running the export command.
- If your transformer was saved with a Python-version-specific `Lambda` layer, re-save it without `Lambda` or export it from the same Python runtime that created it.

## GitHub note

The dataset files are large and are ignored by Git, so they stay on your computer and are not uploaded to GitHub.
