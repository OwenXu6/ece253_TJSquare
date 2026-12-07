# Smartphone Document Enhancement under Uneven Illumination and Motion Blur

ECE 253 (UCSD, Fall 2026) final project of **Team TJ Square**: Wenpeng Xu, Da Zhou.

We restore smartphone photos of documents degraded by uneven illumination and motion blur,
modelled as `Y = clip(k * (L ⊙ X))`, and judge every method by OCR character error rate
(CER, Tesseract 5). For each degradation we compare one classical and one learned method:

| Degradation | Classical | Learned |
|---|---|---|
| Uneven illumination | morphological background division (`close = 15`) | U-Net predicting a gain field (`gain_ub_s`) |
| Motion blur | blind Wiener deconvolution (30 line PSFs, OCR-confidence selection) | MPRNet fine-tuned on synthetic blurred documents (η = 0) |

The final pipeline, frozen on validation data only, is `I_morph(D_mprnet-ft(Y))`. On real
SmartDoc-QA photos with both degradations it lowers test CER from **83.8% to 24.2%**.

The report is [`12_Final_Report/report.pdf`](12_Final_Report/report.pdf).

## Repository layout

```
08_Project_Data/
  DATASET.md            dataset description, splits and sources (in Chinese)
  scripts/              dataset builders, degradation model (degrade.py), OCR/CER evaluation (ocr_eval.py)
  meta/                 per-image indices and document-level splits (no images)
  third_party/MPRNet/   MPRNet architecture (authors' code and license)
11_Experiments/
  run.py                experiment runner: restore -> OCR score -> summary
  lib/                  shared I/O and metrics, method implementations, U-Net
  train_unet.py, train_mprnet.py
  config/frozen.json    every hyper-parameter choice, with its validation evidence
  stage_*.sh            the exact command sequences that were run
  scores/               per-image CER/PSNR for every validation and test run (CSV)
  logs/                 console logs of those runs
  runs/                 training curves; selected U-Net checkpoint (gain_ub_s/best.pth)
  make_report_tables.py, make_figures.py, make_report_figs_extra.py   regenerate the report's tables and figures
  own_pilot.py          OCR-proxy evaluation of our own photos (photos not included)
12_Final_Report/        LaTeX source, tables, figures and compiled PDF
```

## What is not included

- **Datasets.** Download them from the original sources listed in `08_Project_Data/DATASET.md`
  (SmartDoc-QA, SD7K, Kligler, Jung, Hradiš, B-MOD) and rebuild `processed/` with the
  scripts in `08_Project_Data/scripts/`.
- **Restored images and caches** (`11_Experiments/outputs/`, about 8 GB).
- **Fine-tuned MPRNet weights** (77 MB each). Rerun `train_mprnet.py --eta 0`, starting from
  the authors' pretrained deblurring checkpoint.
- **Our own pilot photographs.** Pages P02 and P03 contain personal information, so the photos are
  not published; only their proxy scores (`scores/own_pilot_proxy.csv`) and the page-P01 example
  in the report (`figs/fig_own.png`, a generic printed instruction page) are included.

## Reproducing

Requirements: Python 3.9+, Tesseract 5 (with `eng` and `fra`), and `numpy opencv-python
pillow pytesseract jiwer torch matplotlib`.

```bash
cd 11_Experiments
python3 run.py run -m input -m morph:close=15 -s synth:val:illumination --name demo   # restore + score
python3 run.py summary scores/test_joint_learned.csv                                  # summarize existing scores
python3 make_report_tables.py && python3 make_figures.py && python3 make_report_figs_extra.py   # rebuild tables/figures
```

The `stage_*.sh` scripts list the full validation, training and test runs in order. All
choices were made on validation splits, and each test split was evaluated once after
`config/frozen.json` was fixed.
