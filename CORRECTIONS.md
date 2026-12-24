# Corrections and verification log

This folder is the corrected project. Original files were not changed except where listed below.
`results/results.json` and the saved probabilities are unchanged; the figures are the original PNGs.

## 1. What was actually checked

| Check | Method | Outcome |
|---|---|---|
| Report tables vs. saved results | `verify_results.py` compares every value in Tables 6, 8, 10, 11, 12 against `results/results.json` | All match |
| Per-class precision, recall, F1, accuracy | Recomputed from the saved confusion matrices (`verify_results.py`) | Match Tables 7 and 9 and `test_report` in results.json |
| Macro averages | Recomputed from the confusion matrices | Match (EffNet P 0.9808 / R 0.9807 / F1 0.9806; ResNet P 0.9808 / R 0.9803 / F1 0.9804) |
| Confusion matrix row sums | Compared with class supports | Match the test split (243, 300, 247, 264) |
| Predictions vs. confusion matrix | Predicted-class counts from the saved fold-3 probabilities compared with confusion-matrix column sums | Match for both models |
| Cross-validation mean and std | Recomputed | Match (std is the sample std, ddof = 1: 0.63% / 0.35% validation, 0.82% / 0.46% test) |
| Training-curve claims | Read from the saved histories | Mostly correct; the claims below were corrected |
| Paired comparison of the models | paired t-test over the 5 folds | Difference not significant (validation p = 0.12, test p = 0.17) |

**Important:** "98.10% test accuracy" is the test accuracy of the fold-3 model. Fold 3 was chosen because it has the highest *validation* accuracy, which is a valid selection rule. It is not the typical result. The average over the five fold models is 96.87% (EfficientNetB0) and 97.29% (ResNet50). The report now states both.

The ResNet50 and EfficientNetB0 best-fold test numbers (98.10%) are the same, and both models make 20 errors on the test set.

## 2. Report corrections (`Term_Project_Report.docx` and `.pdf`)

The DOCX in the zip was used as the base because it has embedded figures. The uploaded PDF (v2) still contained "[Figure N]" placeholders, so the new PDF is generated from the corrected DOCX.

1. Team table: names and IDs filled in from the original report (Ahmed Sameh 231017506 CE1; Ahmed Ibrahim Hassan 231007519 CE2; Mazen Magdy 231007503 CE2). Supervisor left as `[Instructor name]` because it is not in the files.
2. ResNet50 early stopping: text said it ended four folds. The histories show it ended all five folds (after 11 to 21 epochs).
3. ResNet50 validation-loss example: "spike to 0.27 in fold 4" was not supported by the data (fold 4 peaks at 0.32 in phase 2). Replaced by the verified fold 2 spike to 0.49 at epoch 5.
4. Learning-rate and epochs text: "1.5 points above validation" corrected to 1.3 to 1.8 points, to match the data.
5. Noise statement: the report claimed that differences below ~1 point "are within seed variation", but no seed study was run. Rewritten to cite the measured fold-to-fold spread (up to 2.2 points for EfficientNetB0).
6. Model comparison: added that the ResNet50 advantage is not statistically significant (paired t-test over folds, p = 0.12 and 0.17).
7. Error pattern: "EfficientNetB0 mostly on glioma, ResNet50 mostly on meningioma" was not supported. The confusion matrices show gliomas called meningioma 7 times (EfficientNetB0) and meningiomas called pituitary 10 times (ResNet50).
8. Conclusion: the 98.10% figure is now identified as the fold-3 model, with the five-fold means given.
9. Table 12: the test-accuracy column now shows the fold-3 value and the five-fold mean.
10. Hyperparameter tables 10 and 11: added a note that some rows are the same run (batch 32 = LR 1e-4; 15 epochs without early stopping = patience None). Each table has 10 distinct runs.
11. Citation [13] (ImageNet) was not cited in the text; now cited in Section 1.
12. Reference [8] volume/article format corrected.
13. Table 5: thousands separators added.

Errors from the older PDF v2 that are not in the corrected DOCX: "ResNet50 detects 100% of normal tissue" (healthy recall is 99.0%; what is 100% is precision); "converges more quickly with higher validation loss" (ResNet50 validation loss is lower); "Table 9 ... fold 3 of the test set" (wording); "[Figure 8]" and "[Figure 9]" dangling placeholders; "patience was increased to 15 epochs" (it was the epoch budget that was 15).

## 3. Notebook corrections (`brain_tumor_classification.ipynb`)

- Team line filled in (same data as above).
- Section references fixed ("section 10" -> "sections 9.3 and 10.3").
- Caveat changed from "half a percentage point" to the measured fold-to-fold spread, and a note added that repeated settings are trained once and reused.
- **Added:** each fold model is saved to `results/<model>_fold<k>.keras` (`run_cross_validation`).
- **Added (section 12):** reloads the best fold and checks that the test accuracy matches the saved result.
- Section 13 renumbered.

No training code, split, seed, hyperparameter, or metric was changed.

**Not run:** the notebook was not re-executed. The two added pieces (saving and reloading) are untested. Run the notebook once on Colab to confirm them. The `.keras` files will be large (about 90 MB per ResNet50 fold).

## 4. Files

- `brain_tumor_classification.ipynb`: corrected notebook (see section 3).
- `Term_Project_Report.docx` / `Term_Project_Report.pdf`: corrected report.
- `verify_results.py`: recomputes the checks above. Run `python verify_results.py "<project folder>"`; it writes `results/verification_output.txt`.
- `results/`: original results, plus `verification_output.txt`.

## 5. Could not be verified or reproduced

- **Training was not re-run.** The Kaggle dataset, the TensorFlow environment and a GPU were not available here, so no model was retrained and no figure was regenerated.
- **Per-image predictions with true labels** are not in the zip. Only probabilities and confusion matrices are. Precision, recall and F1 were recomputed from the confusion matrices, not from per-image labels. The test split cannot be recreated without the dataset.
- **Patient-level leakage** cannot be checked: the dataset does not record patient IDs. The report states this as a limitation.
- **Dataset license (CC0)** and the claim that the Mandal and Nickparvar datasets have matching counts were not checked against the sources.
- **Literature numbers** in Section 2 (for example Cheng et al. 91.28%, Badža and Barjaktarović 96.56%, Deepak and Ameer ~98%) and the reference details were not checked against the papers.
- **Figure images** were not visually inspected one by one in this pass. They are the original PNGs.
- **Hardware and software versions**: TensorFlow 2.21 and Keras 3.15.1 come from the notebook output. The "Colab T4" claim is consistent with the GPU output but was not separately verified.
- **Supervisor name** is not in the files and is left as a placeholder.
- The per-fold GPU runs used mixed precision and cuDNN, which can give slightly different numbers on re-runs.
