# Publishing checklist (author)

Work through this list before making the repository public. Delete this file, or keep it as a record, once every box is ticked.

## Must do

- [x] **GitHub user name.** (done: majid78n) Replace `<user>` in `README.md`, `CONTRIBUTING.md`, `docs/installation.md`, `CITATION.cff` and `notebooks/*.ipynb`.
  `grep -rn "<user>" --include=*.md --include=*.cff --include=*.ipynb .`
- [x] **Thesis title.** Filled in. Still to do: add the link to the thesis PDF on the PoliMi repository once it is public.
- [ ] **Run the verification notebook.** Run `notebooks/verify_equivalence_colab.ipynb` on Colab, commit `verification_report.json` to `results/verification/`, and tick the status in `docs/verification.md`.
- [ ] **Personal paths in the archive.**
  - Several `thesis_reproduction/` scripts contain hard-coded paths of the author's machine (`C:\Users\<name>\...`, `G:\...`). They reveal the Windows user name but no secrets. They were kept to preserve the byte-identical archive.
  - Decide whether to keep them as they are (recommended for provenance) or to redact them. If you redact them, regenerate `checksums.sha256` and note this in `thesis_reproduction/README.md`.
- [ ] **Data licences.** Confirm that the ESMGFZ (GFZ) terms allow publishing a model trained on their products, and the run tables (which contain derived per-cell statistics). Add the required acknowledgement to `README.md` and `models/MODEL_CARD.md`.
- [ ] **ETH / supervisor approval.** Confirm that the supervisors and the institutions agree to the code being public under MIT, and that the licence holder named in `LICENSE` is correct.
- [ ] **Model file size.** `models/patchformer_thesis.pt` is 4.3 MB, which is fine for plain git. Larger future checkpoints should go to a GitHub Release or to Zenodo.

## Should do

- [ ] **Archive DOI.** (The repository is created and pushed: https://github.com/majid78n/gnss-loading-separation.) Original instructions:
  ```bash
  git init && git add . && git commit -m "Release 1.0.0" && git branch -M main
  git remote add origin https://github.com/majid78n/gnss-loading-separation.git && git push -u origin main
  ```
  Then enable the Zenodo GitHub integration, make release `v1.0.0`, and add the DOI badge to the README and the DOI to `CITATION.cff`.
- [x] **CI.** The `tests` workflow passes on GitHub Actions (Python 3.10 and 3.12).
- [ ] **Branch protection.** Protect `main` and require CI before merging.
- [ ] **Issue templates.** Add a bug report and a question template.

## Already done

- MIT licence, citation file, changelog, contributing guide.
- `.gitignore` excludes data, runs and NetCDF/NumPy files.
- `.gitattributes` keeps `thesis_reproduction/` and `results/` byte-identical: no line-ending conversion, so the checksums stay valid.
- The secret scan found no credentials, tokens or keys in the repository.
