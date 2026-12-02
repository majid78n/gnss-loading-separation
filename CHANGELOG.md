# Changelog

## 1.0.0 — first public release (prepared 2 Dec 2026)

- `src/loadsep/`: installable package restructured from the thesis code. Its model, normalisation, split, loss,
  training loop, closed-loop metrics, real-data separation, IGS preprocessing, SINEX and EOST readers and statistics
  are ports of the thesis functions, with the formulas unchanged. Function-by-function origins are listed in
  `docs/code_map.md`.
- New in the package (not used for the thesis results):
  - a Python re-implementation of the Hector white + power-law noise model (`loadsep.noise`), with grid writer;
  - YAML configuration;
  - command-line interface;
  - generic CSV / tenv3 readers;
  - an optional deterministic-GPU flag.
- `models/patchformer_thesis.pt`: the final thesis checkpoint (epoch 214).
- `results/final_run/`: training log, run summary, cell split and per-cell metrics of the thesis run.
- `thesis_reproduction/`: unchanged archive of the scripts that produced every thesis figure and table.
