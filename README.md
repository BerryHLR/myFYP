# Debris Flow Project

This project has two parts:

- `scripts/` for exporting model predictions
- `debris-flow-vision-main/` for the website dashboard

## Required files (new dataset structure)

Export now uses only:

- `test_x.npy`
- `test_y.npy`
- model files (`*.keras`) and stats files (`*_stats.npz`)

You do not need `debris_processed_33.npz` for website export.

## Default path detection

`scripts/export_all_model_results.py` auto-detects:

- models directory: `./models` first, then `./artifacts/models`
- test data: `./test_x.npy` / `./test_y.npy` first, then `./dataset/debris flow/test_x.npy` / `./dataset/debris flow/test_y.npy`, then `./artifacts/datasets/debris flow/test_x.npy` / `./artifacts/datasets/debris flow/test_y.npy`


## 1) Export test results for all 5 models

From project root:

```powershell
python scripts/export_all_model_results.py
```

With your current folder structure, this will automatically use:

```powershell
.\artifacts\datasets\debris flow\test_x.npy
.\artifacts\datasets\debris flow\test_y.npy
```

This writes:

- `debris-flow-vision-main/public/model-results/<run-id>/results.json`
- sample/channel visualization images
- updated `debris-flow-vision-main/public/model-results/manifest.json`

Exported run IDs:

- `baseline-convlstm-33`
- `residual-convlstm-33`
- `residual-transformer-33`
- `residual-unet-33`
- `residual-swin-unet-33`

## Metrics used for model comparison

- Micro metrics: `MAE`, `RMSE`
- Macro perception metrics: `SSIM`, `LPIPS`

Notes:

- `SSIM` is always computed during export.
- `LPIPS` is computed when `torch` + `lpips` are installed.
- If LPIPS dependencies are missing, LPIPS fields are left empty (`-` in UI) and the export notes will state why.

To require LPIPS strictly:

```powershell
python scripts/export_all_model_results.py --lpips-mode required
```

## 2) Start website

```powershell
cd debris-flow-vision-main
npm install
npm run dev
```

Open `http://localhost:8080`

## 3) If your files are in custom paths

```powershell
python scripts/export_all_model_results.py `
  --models-dir D:\path\to\models `
  --test-x-path "D:\path\to\debris flow\test_x.npy" `
  --test-y-path "D:\path\to\debris flow\test_y.npy"
```

## 4) Re-run after updates

When you replace model files or test split files:

1. run `python scripts/export_all_model_results.py`
2. refresh browser


