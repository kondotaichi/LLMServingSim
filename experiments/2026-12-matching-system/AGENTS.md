# Matching-system experiment instructions

These instructions supplement the repository AGENTS.md for this directory.

- Read README.md, PROGRESS.md, and phase2-matching/FOLLOWUP_EVALUATION.md first.
  Dated updates take precedence over historical plans; do not erase history.
- The initial match09b preparation was design only. The subsequent task authorizes
  the external snapshot adapter, PP1 predictor, tests, and archived-case reanalysis.
  Do not edit serving/, ASTRA-Sim, scheduler behavior, profiles, or calibration
  coefficients as part of this implementation task.
- Preserve existing campaigns, model files, frozen coefficients, patches, and
  provenance. Never rerun analyze/prepare into an existing result directory for
  this investigation. Write new small evidence under phase2-matching/reported-results/.
- Keep existing dirty files and submodules intact. Never stash, reset, restore,
  clean, or stage unrelated work. Stage an explicit file list and inspect it
  before committing. Do not force push.
- Distinguish full simulator experiments, archived-log reanalysis, mocked IPC
  replay, and proposed behavior. A mocked replay does not validate backend timing.
- Track nominal arrival, routing attempt, accepted routing, snapshot phase,
  scheduler admission, and first token separately. match09a snapshots precede
  add_done; do not silently reinterpret them as post-completion states.
- Predictor inputs must be immutable, versioned, and available at decision time.
  Future actual completions and evaluation TTFT belong only to evaluation code.
  Known synthetic output lengths are an explicitly labeled ideal-information mode.
- Keep GH200 alpha/gamma from the frozen Phase 1 calibration unchanged; do not
  confuse them with the original real-machine v1 coefficients in README.md.
- Record commands, code/input hashes, coverage, unsupported reasons, and limits
  in PROGRESS.md. Do not claim prediction or matching accuracy before evaluation.
