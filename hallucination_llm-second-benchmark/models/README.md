# Trained Hallucination Detection & Step-Localisation Models

Each `.joblib` bundle stores the frozen architecture trained strictly on its respective dataset (zero ProcessBench supervision or threshold leakage):

- `score_models`: `StandardScaler + LogisticRegression(C=1.0)` solution-level detectors (`ALL` and `ALL + PRM`).
- `step_models`: Hazard `LogisticRegression(C=1.0)` step localisers (`(b)`, `(b) + PRM`, `(f')`).
- `probe`: `StandardScaler + PCA(64) + LogisticRegression(C=0.1)` hidden-state probe (`Qwen2.5-Math-1.5B-Instruct` layer 19 mean-pooled).
- `stacked`: Zero-leakage 5-fold OOF stacked `(f') + probe` step localiser.
- `thresholds`: OOF-calibrated ProcessBench-protocol flag thresholds and PRM step threshold.

## Available Checkpoints

| File | Training Split | Held-Out Test Split | Held-Out Detection AUROC (`ALL + PRM`) | Held-Out Protocol F1 (`ALL + PRM + (f') + probe`) |
|---|---|---|---|---|
| `prm800k_trained_model.joblib` | `prm800k_train` ($n=200$) | `prm800k_test` ($n=100$) | `0.898 [0.821, 0.962]` | `45.7 [30.8, 57.8]` |
| `math_shepherd_trained_model.joblib` | `math_shepherd_train` ($n=200$) | `math_shepherd_test` ($n=100$) | `0.993 [0.978, 1.000]` | `60.3 [45.9, 72.5]` |

## Loading in Python

```python
import joblib, sys
sys.path.insert(0, "src")
import prm800k_train_eval as p8e

bundle = joblib.load("models/prm800k_trained_model.joblib")
print("Calibrated thresholds:", bundle["thresholds"])
```
