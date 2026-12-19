# Source and verification scope

Historical upstream code excerpts were copied from the user's source-only Untitled notebook export. They preserve provenance but may contain notebook state recovery and hardcoded paths. Do not run them as shell scripts.

The original notebook cell 246 is adapted for CLI paths and stdout by the V9 training module. The original cell 248 final inference is separated into reusable Python modules. Feature definitions are extracted from cells 153, 154, 156, 178, 230, 245, and 248. Optional CE verification is based on the previously prepared source-compatible checkpoint script.

The external artifact download URL and grading access are not available yet. The user must supply the real link and run the refactored release against the original SageMaker artifacts. The first-model source notebook is now available, and its retrieval functions have been incorporated into optional replay modules. The additional replay modules require the original early-stage intermediate files and have not been run against AWS. Full raw-data neural-encoder training and embedding regeneration are not part of the default runner. The existing independent replay established exact V9 final CSV parity but did not regenerate all upstream retrieval features or train the encoders.

No leaderboard score should be attributed to a model other than the corresponding actual Kaggle submission. Experimental and report materials are maintained separately.
