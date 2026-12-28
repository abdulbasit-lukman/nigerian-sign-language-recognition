# Nigerian Sign Language (NSL) Alphabet Recognition

Static fingerspelling recognition for Nigerian Sign Language from 21-point hand
landmarks, built as part of Abdulbasit Lukman's ML portfolio and his SignBridge
AI accessibility work for deaf and hard-of-hearing students.

**Question:** can a lightweight classical-ML model recognise static NSL
alphabet handshapes from hand landmarks accurately enough to prototype
fingerspelling input on low-cost devices?

## NSL vs ASL context

Nigerian Sign Language is its own language, used by deaf communities across
Nigeria. Like many sign languages in West Africa it was historically influenced
by American Sign Language (ASL) through deaf education, with additional British
Sign Language influence and local/vernacular signs (Kolawole et al., 2021).
Regional variation exists, and fingerspelling is mainly used for proper nouns,
place names and technical terms — it is not the whole language. A static
alphabet classifier is therefore a building block, not a sign-language
translator.

## Dataset

- **Used:** [the-main-method/NSL-Alphabet-Landmarks](https://huggingface.co/datasets/the-main-method/NSL-Alphabet-Landmarks)
  on Hugging Face, **Apache-2.0**, ungated. 14,993 rows of 21 hand landmarks
  (x, y, z each; wrist at origin), 25 classes: letters **A–I, K–Y** (24 static
  letters; J and Z excluded because they require motion) plus `_` (blank/no
  sign, 102 rows). Roughly 620 samples per letter.
- **Provenance caveat:** the dataset card gives no signer count, signer IDs, or
  collection protocol. That limits what the metrics below can claim (see
  Limitations). Raw data is not redistributed here; `train.py` expects it at
  `data/hand_landmark_data.csv` (download link above).
- **Other NSL datasets found during research:**
  - Adeleke (2026), *Nigerian Sign Language (NSL) Alphanumeric Dataset*,
    Zenodo DOI [10.5281/zenodo.21627167](https://doi.org/10.5281/zenodo.21627167),
    CC BY 4.0 — 33 alphanumeric classes, YOLO-format images, 5 signers with
    signer-isolated splits, but ~17.8 GB, too large for this build.
  - Kolawole et al. (2021/2022), Sign-to-Speech NSL dataset — ~5,000 images,
    137 sign words including the alphabet, 20+ contributors from special
    education schools; hosted on Hugging Face/Lanfrica, CC BY-NC 4.0, gated
    (access request required).

## Methods

- Features (83): wrist-centred, scale-normalised landmark coordinates (63),
  pairwise fingertip distances (10), finger joint angles (10).
- Split: stratified **70/15/15 train/val/test** (10,495 / 2,249 / 2,249).
  No signer IDs exist in the data, so a signer-aware split was impossible.
- Models compared: Logistic Regression, SVM (RBF), Random Forest,
  Hist Gradient Boosting. Best model chosen by validation macro-F1.

## Results (held-out test, n = 2,249)

| Model | Val accuracy | Test accuracy | Test macro-F1 |
|---|---|---|---|
| Logistic Regression | 0.9831 | 0.9813 | 0.9796 |
| **SVM (RBF)** | **0.9929** | **0.9924** | **0.9916** |
| Random Forest | 0.9853 | 0.9867 | 0.9849 |
| Hist Gradient Boosting | 0.9822 | 0.9840 | 0.9795 |

Hardest classes for the SVM were **N** (F1 0.962), **M** (0.968) and the blank
class `_` (0.968) — M/N differ only in thumb placement across folded fingers,
a known confusable pair in fingerspelling. Full per-class metrics:
[`results/metrics.json`](results/metrics.json).

![Confusion matrix](figures/confusion_matrix.svg)
![Per-class F1](figures/per_class_f1.svg)
![Class balance](figures/class_balance.svg)
![Example landmarks](figures/landmark_examples.svg)

## Demo

```bash
python predict.py --landmarks landmarks.csv   # 63 comma-separated values
python predict.py --image hand.jpg            # optional: pip install mediapipe opencv-python
```

The image mode extracts landmarks with MediaPipe Hands, then applies the same
feature pipeline. Verified locally: a held-out-style `L` landmark row predicts
`L`.

## Limitations — read before quoting the accuracy

- **No signer information.** If rows come from few signers or video frames of
  the same sessions, random splitting leaks signer/session identity and the
  99.2% test accuracy is an **upper bound**, not expected performance on a new
  signer. A signer-isolated evaluation (like Adeleke 2026) is the honest next
  step.
- **Static alphabet only.** No J/Z (motion), no words, no continuous signing,
  no facial expression or two-handed signs — most of NSL is not covered.
- **Landmarks in, landmarks out.** Real-world accuracy also depends on the
  landmark detector (lighting, skin tone, occlusion, camera quality), which
  this evaluation does not test.
- **Dataset provenance is thin** (no collection protocol on the card), so
  class definitions should be validated with NSL signers before any deployment
  claim.

## Ethics and next steps

Any future NSL data collection should be done *with* deaf community partners:
informed consent in NSL, signer diversity (region, age, gender, skin tone),
signer IDs recorded for signer-isolated splits, and community review of labels.
Planned: validate on signer-isolated data, add motion letters and common
classroom words, and integrate as a fingerspelling input prototype in
SignBridge AI.

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
# download hand_landmark_data.csv from the dataset link into data/
.venv/bin/python train.py
```

## What I learned

Landmark features make static handshape classification a small, fast classical
ML problem — an SVM beat tree ensembles and logistic regression. The harder
problems are data provenance, signer generalisation and moving from alphabet
shapes to real signing; the model is the easy part.

## References

- the-main-method, *NSL-Alphabet-Landmarks*, Hugging Face, Apache-2.0.
- Adeleke, A. (2026). *Nigerian Sign Language (NSL) Alphanumeric Dataset*.
  Zenodo. doi:10.5281/zenodo.21627167 (CC BY 4.0).
- Kolawole, S. et al. (2022). Sign-to-Speech Model for Sign Language
  Understanding: A Case Study of Nigerian Sign Language. IJCAI 2022;
  arXiv:2111.00995.
