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
  --model-path artifacts/models/convlstm_33feature_model.h5 `
  --dataset-path artifacts/datasets/debris_processed_33.npz `
  --feature-set feature-33 `
  --run-id convlstm-33 `
  --label "33 Features" `
  --output-dir debris-flow-vision-main/public/model-results/convlstm-33
```

## GitHub note

The dataset files are large and are ignored by Git, so they stay on your computer and are not uploaded to GitHub.
