# Brain Tumor Classification from MRI Scans (EfficientNetB0 vs ResNet50)

CC511 Introduction to Artificial Intelligence, term project.
Team: Ahmed Sameh (231017506, CE1), Ahmed Ibrahim Hassan (231007519, CE2), Mazen Magdy (231007503, CE2).

Four-class classification (glioma, meningioma, pituitary tumor, healthy) with transfer learning from ImageNet.
Both models use 5-fold stratified cross-validation on 85% of the data, with a held-out 15% test set.

## Contents
- `brain_tumor_classification.ipynb`: full pipeline (data, models, training, cross-validation, hyperparameter runs, evaluation).
- `Term_Project_Report.pdf` / `.docx`: the report.
- `results/`: saved results (`results.json`), figures, test probabilities, and `verification_output.txt`.
- `verify_results.py`: recomputes the report's tables and metrics from `results/`.
- `CORRECTIONS.md`: log of corrections and what could not be reproduced.

## How to run
1. Open the notebook in Google Colab (Runtime > Change runtime type > T4 GPU) or Kaggle (add dataset `rm1000/brain-tumor-mri-scans`, GPU on).
2. Run all cells. A full run takes a few hours on a T4. Set `QUICK = True` in the configuration cell for a short test run.
3. To check the saved results without training: `python verify_results.py .`

Dataset: Kaggle `rm1000/brain-tumor-mri-scans` (not included in this repository).
