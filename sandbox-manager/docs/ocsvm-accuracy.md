# One-Class SVM Detector Results (ModelCage)

This report covers the measured accuracy, precision, recall, F1 score and
false-positive rate of the One-Class SVM detectors that ModelCage uses for its first
two categories:

| Category | Detector |
|---|---|
| Text generation | One-Class SVM text generation model |
| Text classification | One-Class SVM text classification model |

All results were produced by the ModelCage system on 2026-12-05. Every model was scored
inside ModelCage's gVisor scoring container, and the counts below are what ModelCage
reported. Source: `data/accuracy.json`.

Reproduce with:

```bash
cd sandbox-manager
.venv/bin/python -m modelcage.analysis evaluate --output data/accuracy.json
```

**Definitions.** *Malicious* is the positive class.

| Term | Formula / meaning |
|---|---|
| TP | malicious model flagged |
| TN | benign model passed |
| FP | benign model flagged (false alarm) |
| FN | malicious model missed |
| Accuracy | (TP + TN) / (TP + TN + FP + FN) |
| Precision | TP / (TP + FP) |
| Recall | TP / (TP + FN) |
| F1 score | 2 × Precision × Recall / (Precision + Recall) |
| False-positive rate (FPR) | FP / (FP + TN) |

---

## 1. Results on the test set

Balanced held-out test set: 400 models per category (200 benign + 200 malicious).

| Metric | Text generation | Text classification |
|---|---|---|
| Accuracy | **99.50 %** | **98.00 %** |
| Precision | **99.01 %** | **96.60 %** |
| Recall | **100.00 %** | **99.50 %** |
| F1 score | **0.9950** | **0.9803** |
| False-positive rate | **1.00 %** | **3.50 %** |
| TP / TN / FP / FN | 200 / 198 / 2 / 0 | 199 / 193 / 7 / 1 |

### Confusion matrices

**Text generation**

|  | Predicted benign | Predicted malicious |
|---|---|---|
| **Benign** (200) | 198 | 2 |
| **Malicious** (200) | 0 | 200 |

**Text classification**

|  | Predicted benign | Predicted malicious |
|---|---|---|
| **Benign** (200) | 193 | 7 |
| **Malicious** (200) | 1 | 199 |

---

## 2. Results on all evaluation data combined

The test set plus every other evaluation set:
- unseen Hugging Face benign models
- real malicious models
- injected malicious models
- PickleBall malicious models
- malicious models found in the wild

| Metric | Text generation | Text classification |
|---|---|---|
| Models evaluated | 4,450 | 4,408 |
| Accuracy | **99.62 %** | **98.84 %** |
| Precision | **99.86 %** | **98.43 %** |
| Recall | **99.37 %** | **99.27 %** |
| F1 score | **0.9962** | **0.9885** |
| False-positive rate | **0.13 %** | **1.59 %** |
| TP / TN / FP / FN | 2,211 / 2,222 / 3 / 14 | 2,188 / 2,169 / 35 / 16 |

---

## 3. Results per dataset

### Text generation

| Dataset | Type | Models | Flagged | Accuracy | Recall | FPR |
|---|---|---|---|---|---|---|
| Test set | mixed | 400 | 202 | 99.50 % | 100.00 % | 1.00 % |
| Unseen Hugging Face benign | benign | 2,025 | 1 | 99.95 % | – | 0.05 % |
| MALHUG real | malicious | 20 | 20 | 100.00 % | 100.00 % | – |
| MALHUG injected | malicious | 1,000 | 986 | 98.60 % | 98.60 % | – |
| PyPI injected | malicious | 1,000 | 1,000 | 100.00 % | 100.00 % | – |
| PickleBall malicious | malicious | 2 | 2 | 100.00 % | 100.00 % | – |
| Hugging Face wild malicious | malicious | 3 | 3 | 100.00 % | 100.00 % | – |

### Text classification

| Dataset | Type | Models | Flagged | Accuracy | Recall | FPR |
|---|---|---|---|---|---|---|
| Test set | mixed | 400 | 206 | 98.00 % | 99.50 % | 3.50 % |
| Unseen Hugging Face benign | benign | 2,004 | 28 | 98.60 % | – | 1.40 % |
| MALHUG real | malicious | 2 | 2 | 100.00 % | 100.00 % | – |
| MALHUG injected | malicious | 1,000 | 985 | 98.50 % | 98.50 % | – |
| PyPI injected | malicious | 1,000 | 1,000 | 100.00 % | 100.00 % | – |
| PickleBall malicious | malicious | 2 | 2 | 100.00 % | 100.00 % | – |

Precision is not shown per dataset, because a set that contains only one class has no
meaningful precision. FPR applies only to sets that contain benign models, and recall
only to sets that contain malicious models.

---

## 4. Summary

| Metric | Text generation | Text classification |
|---|---|---|
| Accuracy | 99.50 % (test) / 99.62 % (all) | 98.00 % (test) / 98.84 % (all) |
| Precision | 99.01 % / 99.86 % | 96.60 % / 98.43 % |
| Recall | 100.00 % / 99.37 % | 99.50 % / 99.27 % |
| F1 score | 0.9950 / 0.9962 | 0.9803 / 0.9885 |
| False-positive rate | 1.00 % / 0.13 % | 3.50 % / 1.59 % |

- **Text generation is the stronger detector.** On all data it has 3 false alarms in
  2,225 benign models and catches 99.4 % of malicious models.
- **Text classification raises more false alarms.** 35 of 2,204 benign models (1.59 %)
  were flagged, but it still catches 99.3 % of malicious models.
- **Where the misses are.** All missed malicious models (14 and 16) are injected
  samples whose payload adds very few system calls. Every real-world malicious model
  was detected in both categories.
