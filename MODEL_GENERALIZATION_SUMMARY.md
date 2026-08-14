# Model Generalization and Real-World Readiness

## Decision

No model is approved for unrestricted real-world deployment. High internal accuracy is not treated as proof of reliability.

## Metric meaning

T1, T2, and T3 are interpreted as Top-1, Top-2, and Top-3 accuracy. Best-one accuracy is Top-1.

## Static robust-v2 diagnostic baseline

- Top-1: 0.9948
- Top-2: 0.9974
- Top-3: 0.9985
- Macro F1: 0.9949
- Train-to-test Top-1 gap: 0.0039
- Source groups shared across splits: 372
- External images in the 880-image 'real validation' manifest: 3
- Verdict: controlled pilot only, with abstention and human confirmation.

## Other static checkpoints (internal diagnostics only)

- static_mlp: Top-1 0.9884, Top-2 0.9959, Top-3 0.9975, Macro F1 0.9799
- static_temporal: Top-1 0.9810, Top-2 0.9909, Top-3 0.9917, Macro F1 0.9685
- static_stgcn: Top-1 0.9331, Top-2 0.9802, Top-3 0.9893, Macro F1 0.9003
- These checkpoints use the same non-external test lineage and are not release candidates.

## Motion grouped-v2 ST-GCN

- Unique test tensors: 818
- Top-1: 0.8130
- Top-2: 0.8949
- Top-3: 0.9205
- Macro F1: 0.7606
- Train-to-test Top-1 gap: 0.1679792257916608
- Signer-independent: no; signer IDs are unverified filename heuristics and occur across splits.
- Calibration ECE after temperature scaling: 0.03143870950765306
- Unknown rejection: not_evaluated
- Verdict: research/demo only.

## Required before promotion

- Authoritative signer identities and genuinely held-out signers.
- Enough independent signers per class, or a reduced validated vocabulary.
- A genuinely external static and motion test set.
- Genuine out-of-vocabulary rejection data and a passing precision gate.
- BIM expert review and human-factors testing.
