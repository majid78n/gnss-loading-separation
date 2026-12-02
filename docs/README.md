# Documentation

| If you want to … | Read |
|---|---|
| install the package | [installation.md](installation.md) |
| run the released model on your own GNSS stations | [quickstart.md](quickstart.md) |
| know which files and formats the code expects | [data_requirements.md](data_requirements.md) |
| run each step, with its inputs and outputs | [pipeline.md](pipeline.md) |
| change hyper-parameters or paths | [configuration.md](configuration.md) |
| see the equations and where each one is coded | [method.md](method.md) |
| find the code that implements a function, and its thesis origin | [code_map.md](code_map.md) |
| find the script behind a thesis figure or table | [thesis_mapping.md](thesis_mapping.md) |
| judge whether the package reproduces the thesis | [verification.md](verification.md) |
| know what the method cannot do | [limitations.md](limitations.md) |
| publish this repository (author's checklist) | [publishing_checklist.md](publishing_checklist.md) |

Two kinds of code live in this repository:
- **`src/loadsep/`** is the clean, tested and documented package. Use it.
- **`thesis_reproduction/`** is the frozen, byte-identical archive of what was run for the thesis. Read it to audit, but do not run it. It has its own README and detailed manual (`thesis_reproduction/documentation/code_manual.md`).
