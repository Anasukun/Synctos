# Real-world training contract

The model must recognize sign shape and motion from people it never saw during training. A random clip split cannot measure that ability because clips from the same person share hand proportions, movement habits, clothing, camera position, and background.

## Current dataset decision

The existing BIM Dataset V3 cannot presently support a real-world or signer-independent claim:

- The dataset publisher states that the raw videos belong to a separate Universiti Malaya coursework collection and does not define the three numeric filename fields.
- The authors' report describes collective supervised recording in a controlled environment, but it does not publish a signer roster, session key, or filename convention.
- The linked raw Google Drive folder requires access; no access request has been sent.
- The local index contains 5,827 unique videos across 90 classes. Its filename-derived values are explicitly unverified: 18 classes expose only one apparent value, 36 expose fewer than three, and 87 expose fewer than the nine independent signers required by the production split contract.

Therefore, do not fill `signer_manifest.csv` by copying `heuristic_signer_id`. No valid production retraining command can run until an authoritative roster is supplied or new recordings are collected. This is a data-evidence failure, not a hyperparameter problem.

## Collect the missing evidence

Assign each participant an anonymized, authoritative signer ID. Keep the consent record outside this repository. Do not derive identity from filenames or appearance.

For every retained sign class:

- Record independent people, not repeated downloads or multiple crops from one video.
- Record each person in more than one session, preferably on different days.
- Vary camera model, distance, angle, lighting, clothing, background, signing speed, and partial hand occlusion.
- Include left-dominant and right-dominant signers when the sign permits it. Do not create them by mirroring video.
- Collect incorrect signs, conversational hand movement, no-hand clips, and signs outside the supported vocabulary for rejection testing.
- Have a BIM-qualified reviewer approve the label and signer metadata.

The production split validator requires at least five training signers, two validation signers, and two test signers per class. Each signer/class pair needs recordings from at least two named sessions. These engineering minimums do not guarantee deployment performance. If the available data cannot cover all 90 motion classes, train a smaller vocabulary with proper signer separation.

For the smallest acceptable nine-signer design, assign five people to training, two different people to validation, and two further people to the untouched test set. Record each person twice per retained class in separate sessions. This yields at least 18 independently recorded clips per class before adding rejection examples or a separately collected external test site.

## Record with provenance from the start

Save new motion videos under this exact hierarchy. Use anonymized IDs only:

```text
data/raw/realworld/<site_id>/<signer_id>/<session_id>/<label>/<clip>.mp4
```

Examples:

```text
data/raw/realworld/site-a/signer-001/session-01/hello/clip-01.mp4
data/raw/realworld/site-a/signer-001/session-02/hello/clip-01.mp4
```

Assign each signer to train, validation, or test before model training. Never move a signer between splits after seeing model results.

Generate the collection review sheet and automated quality report:

```powershell
python scripts/prepare_realworld_collection.py scan
```

The scanner verifies the directory contract, computes a SHA-256 digest, opens each video, checks frame count, frame rate, duration, and resolution, and marks duplicate content as failed. It writes:

- `data/metadata/collection_review.csv`
- `outputs/technical_artifacts/collection_coverage.json`

A BIM-qualified reviewer must set `split`, `review_status` (`approved` or `rejected`), `reviewer_id`, and `reviewed_at_utc` for every row. Use an ISO-8601 UTC timestamp such as `2026-08-14T10:30:00Z`. Re-running `scan` preserves those fields only when both the path and file hash are unchanged.

Finalize the authoritative manifest:

```powershell
python scripts/prepare_realworld_collection.py finalize
```

Finalization re-hashes and re-probes the current files. It refuses pending reviews, changed files, duplicate content, failed video quality, signer leakage, fewer than two sessions per signer/class, or incomplete 5/2/2 signer coverage. It then writes `data/metadata/signer_manifest.csv`.

## Build the signer manifest

For an existing dataset that already has an authoritative external roster, generate the draft:

```powershell
python scripts/create_splits.py --write-template
```

The draft is written to `data/metadata/signer_manifest_template.csv`. Fill these fields from an authoritative source. This route is not valid for BIM Dataset V3 unless its owner supplies the missing roster:

- `signer_id`: stable anonymized participant ID
- `session_id`: recording session ID
- `split`: `train`, `validation`, or `test`
- `review_status`: `approved` only after identity and label review
- `reviewer_id`: stable anonymized reviewer ID
- `reviewed_at_utc`: ISO-8601 review timestamp ending in `Z`
- `content_sha256`: verified digest of the source recording

Save the reviewed file as `data/metadata/signer_manifest.csv`.

Assign a participant to one split for the entire dataset. The validator rejects a participant who appears in more than one split, missing classes, unapproved rows, duplicate paths, insufficient signer coverage, and missing repeat sessions.

## Train without using the test set

```powershell
python scripts/create_splits.py
python scripts/build_graph_tensors.py
python scripts/train_motion_stgcn.py
```

Training adds viewpoint, scale, timing, and detector-loss variation to training samples only. Checkpoint selection uses held-out validation macro F1 and penalizes the clean-train versus validation gap. The test split does not select epochs or hyperparameters.

The trainer writes a new candidate under `outputs/checkpoints/motion_stgcn_realworld_v1`. It does not replace the current runtime checkpoint automatically.

Calibrate and evaluate unknown-sign rejection against that same checkpoint:

```powershell
python scripts/evaluate_calibration.py --ckpt-dir outputs\checkpoints\motion_stgcn_realworld_v1
python scripts/evaluate_unknown_rejection.py `
  --ckpt-dir outputs\checkpoints\motion_stgcn_realworld_v1 `
  --unknown-video-dir data\evaluation\unknown_videos
python scripts/evaluate_classifier.py --ckpt-dir outputs\checkpoints\motion_stgcn_realworld_v1
```

Every video under `unknown_videos` must be a reviewed out-of-vocabulary sign, non-sign movement, or no-command example. Do not use random tensors or altered training clips as unknown data.

## Promotion checks

Do not promote the checkpoint until all of these hold on untouched data:

- No signer or source-session overlap across splits
- Motion Top-1 at least 90% and Top-3 at least 96%
- Macro F1 at least 85%
- Train-to-test Top-1 gap no greater than 8 percentage points
- Expected calibration error no greater than 5%
- Unknown-sign rejection precision at least 95% on genuine out-of-vocabulary recordings
- BIM expert review and human-factors acceptance at least 95%

Run the final test after model and threshold choices are frozen. A second organization or collection site should supply the external test set. If any gate fails, keep the model in research mode and collect data that targets the observed failure rather than tuning against the test set.

## Static signs

The same signer rule applies to static signs. The current robust static scores come from reused source lineages and cannot establish generalization. Collect approved signer IDs and a genuinely external image set before retraining the required static ST-GCN.
