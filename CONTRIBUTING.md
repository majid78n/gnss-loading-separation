# Contributing

Issues and pull requests are welcome: bug reports, questions about the method, ports to other data sets.

## Ground rules

1. **`thesis_reproduction/` is frozen.** It is the byte-identical archive of the code behind the thesis
   (checksums in `thesis_reproduction/README.md`). Do not edit it; fix or extend the package in `src/loadsep/`.
2. **Changes that alter numbers must say so.** If a change to `src/loadsep/` changes any result for the thesis
   configuration, explain why in the pull request and in `CHANGELOG.md`, and re-run
   `notebooks/verify_equivalence_colab.ipynb`.
3. **Tests.** Every new function gets a test in `tests/`. Run `pytest` (forward-pass tests are marked `model`).
4. **Style.** `ruff check src tests`; line length 120; docstrings say what a function computes, in which units,
   and which thesis section it implements.

## Development install

```bash
git clone https://github.com/majid78n/gnss-loading-separation.git
cd gnss-loading-separation
pip install -e ".[dev,plots]"
pytest
```
