# CS577 Final Project

Does multilingual training help Gemma 3 disambiguate unseen idioms?

The original Colab experiment is in [CS_577.ipynb](CS_577.ipynb). Ke's debugging
and interpretation follow-up is in [reports/debugging_report.md](reports/debugging_report.md),
with reproducible tables in [reports/analysis](reports/analysis).

### Reproduce the saved-result analysis

Extract the supplied `midi_manifests.zip` and `gemma3_test_predictions.zip` into
the repository root. The extracted data, adapters, archives, credentials, model
cache, and new checkpoints are ignored by Git.

```bash
python scripts/analyze_saved_runs.py \
  --duplicate-predictions gemma3_test_predictions \
  --tokenization reports/analysis/tokenization.json
python -m unittest discover -s tests -v
```

The analysis uses only the Python standard library (Python 3.9+). It checks all
104 prediction/metric combinations, checks split integrity, recreates paired
bootstrap comparisons, exports per-example errors and per-idiom transfer
differences, and evaluates development-selected decision thresholds. It never
modifies the supplied artifacts.

For optional source validation and the static report figure, use an environment
with `pandas`, `pyarrow`, and `matplotlib`:

```bash
python scripts/audit_source.py
python scripts/audit_adapters.py  # also requires numpy and safetensors
MPLCONFIGDIR="$PWD/.cache/matplotlib" python scripts/plot_analysis.py
```

`audit_source.py` downloads the ten small parquet files at the manifest's pinned
revision into `.cache/source_dataset`, verifies the original fields, and adds
source idiom definitions to Jason's review queue. Definitions describe the idiom;
they are not independent judgments of whether an individual example is literal.

### Run GPU checks on Scholar

```bash
bash scripts/setup_gpu.sh
export HF_HOME="$PWD/.cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export XDG_CACHE_HOME="$PWD/.cache"
# Configure locally if needed; never include a token in a script or commit.
.venv/bin/hf auth login
.venv/bin/python scripts/gpu_diagnostics.py preflight
# Optional: recheck label token boundaries and prompt token budgets on CPU.
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/audit_tokenization.py
mkdir -p logs
sbatch --time=00:30:00 slurm/gemma_diagnostics.sbatch \
  reload-check --output experiments/reload_check
```

The setup pins the five core packages to the recorded Colab versions. It puts
the virtual environment, package cache, downloaded Python, and model cache in
this project directory. The Slurm wrapper sets `HF_HOME`, `HF_HUB_CACHE`,
`XDG_CACHE_HOME`, and `TORCH_HOME` here. The pinned base model is
`google/gemma-3-4b-it` at `093f9f388b31de276ce2de164bdc2081324b9767`.
The credential file lives in `.cache/huggingface/token` with mode `0600`.
The supplied local checkpoint option requires that same revision.

The default job requests one A40. A30 slices can be requested explicitly for
the reload diagnostic using `--gres=gpu:1 --constraint=A30-MIG --mem=24G`.
The two-adapter reload check completed on an A30 6 GB slice; its largest recorded
reserved-memory peak was 5.61 GiB. See [GPU evidence](reports/gpu/reload_check/reload_summary.csv).
Training on these slices also requires the wrapper's expandable allocator;
the default allocator exhausted memory before completing the first epoch.
CUDA 13 wheels do not support Scholar's older V100 cards; use the provided
A40/A30 job configurations. GPU execution is refused outside a Slurm job.

Fresh pilot example, keeping all test examples out of training and selection:

```bash
sbatch slurm/gemma_diagnostics.sbatch train \
  --target Javanese --seed 17 \
  --conditions target_only target_plus_multilingual \
  --learning-rates 0.0002 0.0001 0.00005 --epochs 3 \
  --output experiments/dev_pilot
```

This saves and evaluates every epoch. Training configurations include manifest
hashes, model revision, package versions, label token IDs, and notebook hash.
Each configuration gets a separate directory; an existing directory is rejected
to prevent accidental reuse or overwrite. Use a new output root to repeat a run.
If jobs run concurrently, give each job a different output root.

The completed pilot used A30 slices with `--gres=gpu:1 --constraint=A30-MIG
--cpus-per-task=2 --mem=24G`, one job per condition. Jobs 496523 and 496524
completed all six adapters and 18 checkpoints. `2e-4` at epoch 3 remained the
best common dev setting. Re-export their small results and plot with:

```bash
python scripts/summarize_gpu_pilots.py \
  experiments/pilot_target_only_v2 experiments/pilot_multilingual_v2
python scripts/plot_gpu_pilots.py
```

The [GPU report tables](reports/gpu/pilots/common_settings.csv) and predictions
are tracked in Git; checkpoint weights remain local.

The notebook also checks completion-marker hyperparameters before reusing a
run. Set a new `EXPERIMENT_TAG` in its setup cell before changing learning rate,
batch size, epoch count, or rank. The original archive remains the original
experiment; the standalone runner implements the follow-up protocol.

### Team handoff

Alexander: inspect the GPU reload comparison and per-epoch development results
before expanding the grid. Jason: use
[manual_review_with_definitions.csv](reports/analysis/manual_review_with_definitions.csv)
for interpretation and native-speaker review; fill `review_category` and
`reviewer_notes` in a copy because regeneration replaces generated tables.
Ke: integrate the audit, figures, and follow-up results with the report.

The test split has already been inspected. Subsequent tuning is exploratory;
retain the original results and use a new held-out evaluation or a predeclared
cross-validation protocol for a new confirmatory claim. The notebook's existing
confidence intervals resample idioms with the three training seeds fixed.

Source data: [MIDI / MultIdiom by Almheiri et al.](https://huggingface.co/datasets/Almheiri/MultIdiom),
licensed [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
The context and definition columns in the generated tables are attributed
excerpts/transformations of that dataset under the same license. Analysis code,
checks, and the debugging draft were prepared with Codex assistance; the team
should verify interpretations before submission.
