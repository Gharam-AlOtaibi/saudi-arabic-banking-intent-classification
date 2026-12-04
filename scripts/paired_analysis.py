from pathlib import Path
from math import comb
import json
import numpy as np
import pandas as pd

folder = Path(__file__).resolve().parents[1] / "results"

rows = pd.read_csv(folder / "x_predictions.csv", encoding="utf-8-sig")
cols = ["label", "baseline_prediction", "augmented_prediction"]
assert len(rows) == 95 and rows.sample_id.notna().all() and rows.sample_id.is_unique
assert rows[cols].notna().all().all()
gold, baseline, augmented = [rows[c].str.strip().to_numpy() for c in cols]
labels = np.unique(gold)
assert len(labels) == 6 and all((a != "").all() for a in (gold, baseline, augmented))

# Each resampled row carries its reference and both predictions together.
# Keep the observed support of each reference intent fixed.
rng = np.random.default_rng(42)
groups = [np.flatnonzero(gold == label) for label in labels]
draws = np.concatenate([rng.choice(g, size=(5000, len(g))) for g in groups], axis=1)

def macro_f1(predictions, indices):
    per_class = []
    for label in labels:
        reference = (gold == label)[indices]
        predicted = (predictions == label)[indices]
        tp = (reference & predicted).sum(axis=1)
        per_class.append(2 * tp / (reference.sum(axis=1) + predicted.sum(axis=1)))
    return np.mean(per_class, axis=0)

original = np.arange(len(rows))[None, :]
b = macro_f1(baseline, original).item()
a = macro_f1(augmented, original).item()
assert np.allclose([b, a], [0.526522, 0.512812], atol=1e-6, rtol=0), "Check the scoring labels and file version."
deltas = 100 * (macro_f1(augmented, draws) - macro_f1(baseline, draws))
low, high = np.percentile(deltas, [2.5, 97.5])
corrected = int(((baseline != gold) & (augmented == gold)).sum())
new_errors = int(((baseline == gold) & (augmented != gold)).sum())
assert (corrected, new_errors) == (8, 12)
n = corrected + new_errors
p = min(1., 2 * sum(comb(n, k) for k in range(min(corrected, new_errors) + 1)) / 2**n)
result = dict(n_posts=len(rows), bootstrap_draws=len(draws), seed=42,
              baseline_macro_f1_pct=100*b, augmented_macro_f1_pct=100*a,
              delta_macro_f1_pp=100*(a-b), ci95_low_pp=float(low), ci95_high_pp=float(high),
              corrected=corrected, new_errors=new_errors, mcnemar_accuracy_p=p)
output = folder / "x_paired_statistics.json"
output.write_text(json.dumps(result, indent=2), encoding="utf-8")
print(f"Macro-F1 change: {100*(a-b):+.2f} pp (95% paired bootstrap CI {low:+.2f} to {high:+.2f})")
print(f"Exact McNemar test on accuracy: p = {p:.4f}")
print(f"Saved: {output}")
