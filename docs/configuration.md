# Configuration

- **Where the settings live.** Training and closed-loop evaluation read one YAML file. `configs/closed_loop_thesis.yaml` holds the exact thesis values, and `src/loadsep/config.py` defines every key, with its default.
- **Strict keys.** Unknown keys are an error, so a typo cannot be silently ignored.
- **Record of each run.** The resolved configuration is saved as `runs/<name>/config.yaml` with each run.

| Key | Thesis value | Meaning |
|---|---|---|
| `name` | `patchformer_land_4src_direct_noise_8k2k` | run name; outputs go to `out_dir/name/` |
| `out_dir` | `runs` | |
| `data.data_dir` | `data/grids` | folder of the four grid files |
| `data.files.{NTAL,NTOL,HYDL,Noise}` | `*_1deg.nc` | file names inside `data_dir` |
| `data.variable` | `up` | data variable name in the files |
| `data.read_block_days` | 512 | days read per NetCDF access (memory only) |
| `split.n_sampled` | 10000 | cells drawn for training + validation |
| `split.n_train` / `n_val` | 8000 / 2000 | the remaining candidates are the test set |
| `model.patch` | 32 | days per patch (token) |
| `model.d_model` | 128 | embedding width |
| `model.n_heads` | 4 | attention heads |
| `model.n_layers` | 4 | Transformer encoder layers |
| `model.d_ff` | 256 | feed-forward width |
| `model.dropout` | 0.1 | |
| `model.max_patches` | 4096 | length of the positional-encoding table. It must stay 4096 to load the released checkpoint. |
| `loss.w_src` | [1, 2, 1, 0.2] | source weights w_c (NTAL, NTOL, HYDL, Noise) |
| `loss.w_recon` | 0.5 | weight of the reconstruction term |
| `train.epochs` | 220 | |
| `train.patience` | 40 | early stopping on the validation loss |
| `train.batch` | 16 | |
| `train.lr` | 1e-3 | Adam; cosine annealing over `epochs` |
| `train.eval_batch` | 64 | batch size for the validation loss |
| `train.seed` | 0 | split, weight initialisation and batch order |
| `train.deterministic` | false | true forces deterministic cuDNN kernels. This is slower, and the thesis run did not use it. |
| `train.device` | auto | `auto`, `cpu`, `cuda`, `cuda:1` … |
| `train.log_every` | 5 | print every n epochs |
| `eval.chunk` | 512 | cells per inference batch in `evaluate` |

Values that are **not** configurable, because they are part of the method:
- the normalisation (x − mean)/(std + 1e-6);
- λ_c = 1/(var + 1e-8);
- the candidate rule (`candidate_mask`, HYDL constant over 365 days).

To change them, edit the code and document the change.
