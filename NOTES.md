# Defence notes — NSL alphabet recognition

Plain-language explanations so Abdul can defend this project if asked.

- **What are hand landmarks?** 21 (x, y, z) points on the hand (wrist, knuckles,
  fingertips) from a hand-tracking model such as MediaPipe. Using landmarks
  instead of raw images makes the model small, fast and background-invariant.
- **Why normalise?** Landmarks are centred on the wrist and scaled by hand size,
  so the classifier sees hand *shape*, not where the hand is in the frame or
  how big it appears.
- **Extra features:** fingertip distances and finger joint angles describe the
  same shape in ways that separate similar letters (e.g. M vs N thumb position).
- **Why did SVM win?** 83 smooth geometric features, ~10k training rows, 25
  classes: an RBF SVM draws flexible boundaries in that feature space and
  generalises well at this scale. Trees must approximate smooth boundaries with
  axis-aligned splits, so they trail slightly.
- **Why is 99% not the full story?** The dataset has no signer IDs. If many
  rows are frames from the same signers/sessions, train and test share signer
  identity — leakage. Real performance on a *new* signer will be lower. The
  honest fix is signer-isolated splitting with recorded signer IDs.
- **Why no J and Z?** Both are motion signs; a single static landmark frame
  cannot represent them. They need video/sequence models.
- **Alphabet ≠ language.** Fingerspelling covers names and technical terms.
  NSL grammar uses space, movement, facial expression and two-handed signs.
  This project is an input building block for SignBridge AI, not a translator.
- **NSL vs ASL:** NSL was influenced by ASL through deaf education, with BSL
  and local signs mixed in, and regional variation. Do not claim an ASL model
  is an NSL model — this model was trained on data labelled NSL, and even then
  the labels should be validated with NSL signers.
- **Likely questions:** "How many signers?" (unknown — dataset card doesn't
  say; that's the main limitation). "Would it work on my hand?" (untested on
  new signers; landmark detector quality also matters). "Why not a CNN?"
  (landmarks + SVM is lighter, faster, and enough for static shapes; CNNs help
  when raw images/words/motion are involved).
