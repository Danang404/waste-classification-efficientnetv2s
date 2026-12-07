<h1 align="center">♻️ Multi-Category Recyclable Waste Classification<br>with EfficientNetV2-S and Grad-CAM</h1>

<p align="center">
  Duplicate-free evaluation, two-phase transfer learning, and interpretability for 12-class waste images.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-EfficientNetV2--S-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/Test%20accuracy-97.50%25-2ea44f" alt="Accuracy">
  <img src="https://img.shields.io/badge/Macro%20F1-0.963-2ea44f" alt="Macro F1">
  <a href="https://colab.research.google.com/github/Danang404/waste-classification-efficientnetv2s/blob/main/Garbage_Classification_EfficientNetV2_S.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open in Colab"></a>
  <a href="https://doi.org/10.5281/zenodo.XXXXXXX"><img src="https://img.shields.io/badge/DOI-Zenodo-blue" alt="DOI"></a>
</p>

This repository contains the code for the paper **"Multi-Category Recyclable Waste Classification Using EfficientNetV2-S and Gradient-weighted Class Activation Mapping"** (*Sinkron: Jurnal dan Penelitian Teknik Informatika*). It extends our earlier MobileNetV2 study to 12 waste categories, and focuses on three things that are often skipped in waste-classification work: removing near-duplicate images **before** splitting, ablating the training recipe, and checking what the model actually looks at.

<p align="center">
  <img src="assets/fig1_workflow.png" width="90%" alt="Research workflow">
</p>

## Highlights

- **Leak-free split.** The public dataset contains exact and near-duplicate images. We link duplicates with MD5 and a 64-bit dHash (Hamming distance ≤ 4), keep one image per class in each group, and split by group. In the original random split, 4.7% of test and 5.5% of validation images had a near-duplicate in another subset; after removal, none do at the removal threshold.
- **Two-phase transfer learning.** Phase 1 trains only the classifier head (ImageNet-pretrained backbone frozen); Phase 2 fine-tunes all layers with a much smaller learning rate.
- **Class weighting** for the 8.8:1 raw imbalance (9.7:1 after deduplication).
- **Honest ablations** with bootstrap confidence intervals and exact McNemar tests.
- **Interpretability.** Grad-CAM on correct and misclassified images, plus a deletion test against random masks.

## Results

Test set: 2,160 images, 12 classes, one run with a fixed seed (123).

| Configuration | Test accuracy (%) | Macro F1 |
|---|---:|---:|
| **Proposed: two-phase + class weights** | **97.50** | **0.963** |
| Two-phase, no class weights | 97.41 | 0.964 |
| Single-phase fine-tuning | 97.50 | 0.966 |
| Frozen backbone, Phase 2 schedule | 91.39 | – |
| Phase 1 only (frozen backbone) | 92.04 | – |

The main model reaches 97.50% accuracy (95% bootstrap CI 96.81–98.10%), macro F1 0.963, and macro one-vs-rest AUC 0.998. Unfreezing the backbone adds about 6 percentage points over the frozen baselines (exact McNemar, p < 0.001). Class weighting and the two-phase schedule are statistically indistinguishable from the single-phase recipe on this test set, so we do not claim an advantage for them. Metal and white-glass are the hardest classes; most remaining errors are clothes → shoes and cardboard → paper.

<table>
  <tr>
    <td width="50%"><img src="assets/fig2_leakage_audit.png" alt="Leakage audit before and after duplicate removal"></td>
    <td width="50%"><img src="assets/fig4_training.png" alt="Training progress"></td>
  </tr>
  <tr>
    <td align="center"><sub><b>Leakage audit</b> before and after duplicate removal. The ≤ 6 column is a sensitivity check, not the removal threshold.</sub></td>
    <td align="center"><sub><b>Training progress</b> for Phase 1 (head only) and Phase 2 (fine-tuning).</sub></td>
  </tr>
  <tr>
    <td><img src="assets/fig5_confusion_matrix.png" alt="Confusion matrix"></td>
    <td><img src="assets/fig6_gradcam.png" alt="Grad-CAM examples"></td>
  </tr>
  <tr>
    <td align="center"><sub><b>Confusion matrix</b> on the test set (counts and row-normalized).</sub></td>
    <td align="center"><sub><b>Grad-CAM</b> for correct (a) and misclassified (b) images.</sub></td>
  </tr>
</table>

## Model

EfficientNetV2-S pretrained on ImageNet (torchvision), with the original classifier replaced by `Dropout(0.4) → Linear(1280, 12)` (15,372 trainable parameters in Phase 1; about 20.2 M in total).

<p align="center"><img src="assets/fig3_architecture.png" width="80%" alt="Model architecture"></p>

| Setting | Phase 1 | Phase 2 |
|---|---|---|
| Trainable layers | Classifier head | All layers |
| Optimizer | Adam | Adam |
| Learning rate | 1e-3 | 1e-5 |
| Max epochs | 10 | 15 |
| Early-stopping patience | 5 | 3 |
| Scheduler | ReduceLROnPlateau (factor 0.5, patience 2) | same |

Other settings: input 224×224, batch size 32, cross-entropy with class weights, mixed precision, seed 123. Training augmentation: horizontal flip (p = 0.5), rotation ±20°, random resized crop (scale 0.8–1.0), ImageNet normalization.

## Repository structure

```
.
├── Garbage_Classification_EfficientNetV2_S.ipynb   # full pipeline: EDA → dedup → split → training → ablation → Grad-CAM
├── figures/                                        # figures generated by the notebook (PNG 300 dpi, main ones also PDF)
├── results/                                        # saved metrics, audit tables, and per-experiment outputs
├── assets/                                         # figures used in this README
├── requirements.txt
├── LICENSE
└── README.md
```

The notebook is organized by stage (data collection, EDA, duplicate removal, group-wise split, preprocessing, two-phase training, ablation, evaluation and Grad-CAM, leaderboard). Each experiment saves its results to disk and is skipped on re-run if already finished, so an interrupted Colab session can resume.

## Getting started

**1. Get the data.** Download *Garbage Classification (12 classes)* from Kaggle ([mostafaabla/garbage-classification](https://www.kaggle.com/datasets/mostafaabla/garbage-classification), Mohamed, 2020). Zip the folder that contains the 12 class folders as `raw.zip` and upload it to `/content/raw.zip` in Colab. The notebook finds the class folders automatically, even inside a wrapper folder.

**2. Run on Colab** (a GPU runtime is recommended). Click the *Open in Colab* badge above, then run the cells from top to bottom. Results, checkpoints, and figures are written to `garbage_experiments_clean/` on Google Drive (`USE_DRIVE = True`) or to `/content/` otherwise.

**3. Run locally.** Install the dependencies and open the notebook in Jupyter. Set `USE_DRIVE = False`, and change `ZIP_RAW` and the output paths in the configuration cells.

```bash
pip install -r requirements.txt
jupyter notebook Garbage_Classification_EfficientNetV2_S.ipynb
```

Notes:
- The "before" bars in the leakage audit need the original random split as `processed.zip`. This split is not distributed here; if it is missing, the notebook skips that part and still builds the duplicate-free split and all other results.
- Choose which experiments run with the `RUN` dictionary (split, full model, ablations, Grad-CAM). Multi-seed runs are optional and off by default.
- Mixed-precision training on GPU is not bit-for-bit deterministic, so re-runs can differ from the paper by a few images. The saved splits (`splits/clean.json`) make the data side exactly reproducible.

## Citation

If you use this code, please cite the paper (details to be updated after publication):

```bibtex
@article{prakosa2026waste,
  title   = {Multi-Category Recyclable Waste Classification Using EfficientNetV2-S and Gradient-weighted Class Activation Mapping},
  author  = {Prakosa, Danang Yudo and Rahardi, Majid},
  journal = {Sinkron: Jurnal dan Penelitian Teknik Informatika},
  year    = {2026},
  doi     = {10.33395/sinkron.xxx.xxx}
}
```

## Acknowledgments

Dataset: Mohamed (2020), *Garbage Classification (12 classes)*, Kaggle. Model: Tan & Le (2021), *EfficientNetV2*. Grad-CAM: Selvaraju et al. (2020).

## License

Code is released under the MIT License (see `LICENSE`). The dataset keeps its original license on Kaggle.
