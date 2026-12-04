# Evaluating Saudi Arabic Data Augmentation for Banking Intent Classification

Gharam Saeed Mutlaq Alotaibi · Advanced Natural Language Processing · Umm Al-Qura University

Does adding 30 manually rewritten Saudi Arabic training examples improve a 77-intent banking classifier? Two AraBERTv02 runs used the same training script and validation split. The baseline used 21,559 MSA and Palestinian examples. The augmented condition appended five rewrites for each of six selected intents. A separate human-reviewed external set contained 95 Arabic banking posts. Dialect membership is uncertain for some posts.

## Reproduce the external comparison

From the repository root, run:

```sh
python -m pip install -r requirements.txt
python scripts/paired_analysis.py
```

The script reads the reference and both predictions per sample from `results/x_predictions.csv`, checks the published scores and writes `results/x_paired_statistics.json`. No GPU or model weights are required for this analysis. Accuracy declined from 47/95 to 43/95. The exact paired McNemar test gave p = 0.5034. The six-reference-intent macro-F1 change was -1.37 percentage points, with a 95% paired, intent-stratified bootstrap interval of -13.25 to +10.26 (5,000 draws).

| Test set | Baseline macro-F1 | Augmented macro-F1 |
|---|---:|---:|
| Saudi | 82.27 | 83.00 |
| MSA | 92.14 | 92.39 |
| Palestinian | 90.05 | 90.13 |
| X | 52.65 | 51.28 |

## Data and attribution

The author manually rewrote 30 training queries in Saudi Arabic, five per intent, preserving their original labels. For the separate X evaluation set, the author reviewed candidate posts, corrected preliminary intent labels where needed, recorded dialect indicators from the wording, and excluded unsuitable cases. Seven of the initial 100 candidates were removed and two additional posts were accepted after review, yielding 95. The public predictions file contains the final intent labels and model outputs; dialect indicators and post text remain outside this file.


The original benchmark is [ArBanking77 by Sina Lab](https://github.com/SinaLab/ArBanking77/tree/2e3a5639e254bc28828ed0af6d3059d64d3b97fc), described by [Jarrar et al. (2023)](https://aclanthology.org/2023.arabicnlp-1.22/). The 30 rows in `data/saudi_rewrites_30.csv` are Saudi Arabic adaptations of selected training queries, with the original intent labels. The adaptation is distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/); the upstream notice is included in `data/ArBanking77-LICENSE.txt`.

To reconstruct the augmented training file, download the pinned original training CSV and run this Python snippet from the repository root:

```python
import pandas as pd
base = pd.read_csv("Banking77_Arabized_MSA_PAL_train.csv")
extra = pd.read_csv("data/saudi_rewrites_30.csv")
assert len(base) == 21559 and len(extra) == 30
pd.concat([base, extra], ignore_index=True).to_csv(
    "phase3_augmented_train.csv", index=False, encoding="utf-8-sig"
)
```

The X predictions table contains internal row identifiers and labels. Public materials omit post text and platform identifiers. The released file supports rescoring both systems. Fresh inference on the same posts requires the privately held external text.

## Training notebook

The annotated Colab notebook preserves the original code, including environment setup, checkpoint development, recovery after epoch 17, baseline evaluation, and the Phase 3 augmentation experiment. Outputs were cleared for distribution. This is the experiment record: diagnostic and recovery cells correspond to particular runtime states. Review their headings before executing individual sections. Training requires Colab, the pinned repository, experiment files and writable Drive paths. The notebook documents how the resumable training script was constructed. Saved model weights and Drive checkpoints are external to this repository.

Both runs used seed 42, 20 epochs, a learning rate of 0.00004, training batch size 64 and maximum sequence length 128. Results reflect one run per condition.

## Original experiment records

| Artifact | Contents |
|---|---|
| [Baseline configuration](configs/baseline/run_configuration.json) | Original training command, dataset and script checksums, and checkpoint policy. |
| [Augmented configuration](configs/augmented/run_configuration.json) | Saved training command and checksums after appending the Saudi rewrites. |
| [Four-set comparison](results/comparison.csv) | Macro-F1 scores on a 0-1 scale and changes in percentage points. Benchmark baseline scores are from Phase 2. |
| [Evaluation metrics](results/evaluation_metrics.json) | Baseline results on X and augmented results on all four sets, including per-intent metrics. |
