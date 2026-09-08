# MINT30M private source snapshot

- Original project: `/home/jykd/Desktop/MINT30M`
- Upstream: https://github.com/RenMing-Huang/MINT.git
- Original branch: `main`
- Base HEAD: `c7006c7bfc19a034e0a1acdb857691290e5de5c8`
- Original tracked source was clean. The four authored untracked additions
  preserved here are `eval_runtime/eval_mint_light_libero.py`,
  `eval_runtime/monitor_eta.py`, `eval_runtime/libero_config/config.yaml`, and
  `eval_runtime/policy_config/config.json`.

This is the newer MINT/MINT-Light checkout, **not interchangeable** with the
separate older `/home/jykd/mint-eval` snapshot. This tree preserves SDAT source,
both policy plugins, the training script, dependency declarations, license,
documentation source/static figures, and the four local evaluation files.
The original indexed tree contains no Git submodule entries.

`requirements.txt` pins `lerobot==0.5.1` and records the other dependency
constraints, including Torch, timm, Transformers, and model-training tools.
Most of those are lower bounds rather than immutable environment pins. Local
evaluation configuration points to LIBERO and VLA-Mint dataset directories;
those data are not bundled. The separate LIBERO checkout was at
`8f1084e3132a39270c3a13ebe37270a43ece2a01` during backup.

Excluded: 743 installed environment-overlay files, 28 model/cache files, and
117 upstream demonstration-video files. Pretrained weights/tokenizers and
gated or downloaded datasets must be acquired independently under their own
access/license requirements. Documentation video links will require restoring
the pinned upstream media. This is not a complete runnable model environment.

The original worktree/branch/HEAD were left unchanged and copied source bytes
were verified. This new local staging repository has no configured remote and
no commit; no push, model evaluation, training, or robot command was performed.
Any upload destination must be private and user-owned, not upstream MINT.
