# CS577 Final Project

Does multilingual training help Gemma 3 disambiguate unseen idioms?

For a **single-file team handoff**, share
[CS577_Ke_Team_Update.ipynb](CS577_Ke_Team_Update.ipynb). Its 12 cells include
verified results, Jason's review queue, complete training/evaluation code, and
frozen data splits/configurations. No checkout or separate scripts are needed.
Expand the implementation cells to inspect the code. Choose a suite and enable
the setup/training switches to reproduce it on an allocated GPU or in Colab;
there are no Slurm scripts or job submissions in this notebook. Model weights
download separately using approved Gemma access, into the configured project
cache. The default cells unpack the code/data and verify saved results without
training or downloading a model. Historical GPU types are documented in the notebook.

The original Colab experiment is in [CS_577.ipynb](CS_577.ipynb). Ke's debugging
and interpretation follow-up is in [reports/debugging_report.md](reports/debugging_report.md),
with reproducible tables in [reports/analysis](reports/analysis).

The loss/batching follow-up completed **39 training runs and 15 locked test evaluations**.
Javanese multilingual test paired accuracy improves from 64.9% to **75.4%**
against fresh full-A30 controls, but it does not establish superiority over
target-only: the fresh original, matched-recipe, and dev-tuned target-only
results are 73.7%, 80.7%, and 82.5%. The original archived target-only result
was also 75.4%. The notebook's new bottom cells show the completed comparison;
the original cells and outputs are preserved.

### Additive data and target-finish experiment

The further **additive-data and target-finish experiment** is specified in
[its protocol](reports/gpu/additive/protocol.json), with an additional
[original-budget target-only reference](reports/gpu/additive/anchor_protocol.json).
It retains all 50 target idioms and compares 150-row target-only repetition,
target plus three auxiliary languages, target plus Sundanese, and two multilingual
epochs followed by one target-only epoch. All use candidate CE at LR `2e-4`.
Main groups match 57 updates, row budgets, and per-update label counts; the
100-row reference retains the original 39-update budget. All new groups use full
A40, with seeds 17/29/43 and an epoch-3 **dev-only** endpoint.

All **15 runs are complete and audited**. Mean dev paired accuracy: target-only
100 rows **57.9%**, target-only 150 rows **66.7%**, additive multilingual
**38.6%**, Sundanese-only auxiliary **70.2%**, and target finish **45.6%**.
The related-language arm has a small numerical lead, but its +3.5-point
difference from the matched control is inconsistent across seeds; it is not
a demonstrated win for the original three-language auxiliary mixture.
See the [results](reports/gpu/additive/summary.csv) and
[full interpretation](reports/debugging_report.md).

A final [six-run staged follow-up](reports/gpu/staged/protocol.json) separates
auxiliary pretraining from full-target training with a fresh optimizer and
lower target LR. **All six runs are complete and audited.** Multilingual reaches
**61.4%** versus **56.1%** for identically staged target-only (+5.3 points;
seed differences +21.1 / −5.3 / 0.0). It remains below the earlier **66.7%**
target-only control. Both staged methods reached 68.4% at epoch 5; the fixed
endpoint is epoch 6. See the [staged results](reports/gpu/staged/summary.csv).
All 21 new A40 runs are included in the single-file handoff; no further runs
are pending for these studies.

Live training manifests are in `reports/gpu/additive/manifests_aligned/`.
The earlier `manifests/` preserve the initial unaligned declaration; those runs
were cancelled before any dev result completed and are excluded. To reproduce
the fixed task lists, first change their output directories to unused locations:

```bash
sbatch --array=0-11%2 --gres=gpu:nvidia_a40:1 --constraint=A40 \
  --time=00:20:00 --export=ALL,CS577_RUNNER=scripts/run_intervention_task.py \
  slurm/gemma_diagnostics.sbatch reports/gpu/additive/tasks.json
sbatch --array=0-2%2 --gres=gpu:nvidia_a40:1 --constraint=A40 \
  --time=00:15:00 --export=ALL,CS577_RUNNER=scripts/run_intervention_task.py \
  slurm/gemma_diagnostics.sbatch reports/gpu/additive/anchor_tasks.json
# After all 15 runs complete:
python scripts/summarize_additive_experiment.py
MPLCONFIGDIR="$PWD/.cache/matplotlib" python scripts/plot_additive_experiment.py
```

### Reproduce the original saved-result analysis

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

### Multilingual mixture experiment

The multilingual mixture follow-up is specified in
[protocol.json](reports/gpu/mixtures/protocol.json). It fixes the training budget
and compares the original controls with 76% target, 88% target, and a 50% target
mixture emphasizing the related auxiliary language. Every mixture retains all
three auxiliary languages. Training manifests and composition hashes are tracked
in [reports/gpu/mixtures](reports/gpu/mixtures); the builder is
`scripts/prepare_mixture_experiment.py` (it refuses to overwrite existing manifests).

All 22 runs are complete. The frozen 76% target mixture did not beat the fresh
target-only mean on the additional seeds: UAE 68.4% versus 73.7%, Javanese 47.4%
versus 50.0%, on dev. See the [full report](reports/debugging_report.md),
[validation table](reports/gpu/mixtures/validation_summary.csv), and
[figure](reports/gpu/mixtures/mixture_results.png). All 66 checkpoint metrics
were recomputed from their predictions. No new test evaluation was performed.

Reproduce the two-stage experiment in fresh output directories (edit the task
JSON output paths when rerunning):

```bash
sbatch --array=0-9%2 --gres=gpu:1 --constraint=A30-MIG \
  --cpus-per-task=2 --mem=24G --time=00:20:00 \
  --export=ALL,CS577_RUNNER=scripts/run_mixture_task.py \
  slurm/gemma_diagnostics.sbatch reports/gpu/mixtures/screen_tasks.json
# After all screening tasks complete, freeze one shared mixture using seed 17:
python scripts/summarize_mixture_experiment.py screen
sbatch --array=0-11%2 --gres=gpu:1 --constraint=A30-MIG \
  --cpus-per-task=2 --mem=24G --time=00:20:00 \
  --export=ALL,CS577_RUNNER=scripts/run_mixture_task.py \
  slurm/gemma_diagnostics.sbatch reports/gpu/mixtures/validation_tasks.json
# After all validation tasks complete:
python scripts/summarize_mixture_experiment.py validation
MPLCONFIGDIR="$PWD/.cache/matplotlib" python scripts/plot_mixture_experiment.py
```

For the actual run, the eight validation controls were queued independently
using `validation_control_tasks.json`; after selection only indices `2,5,8,11`
of `validation_tasks.json` need submission. Do not submit the controls twice.
The mixture dispatcher uses the cached pinned model offline. The training
implementation and evaluation functions are shared with the earlier pilots.
The primary endpoint is epoch 3; earlier epochs are diagnostic. Seeds 29 and 43
check training stability on the same dev idioms, not independent held-out data.

### Controlled batching, objective, and training-duration experiments

The next experiment isolates random versus label-balanced batches and SFT
versus binary cross-entropy on the two candidate-label scores. Its
[predeclared protocol](reports/gpu/interventions/protocol.json) uses Javanese,
three seeds, both original data conditions, and all four training recipes:
24 adapters. Each epoch still presents every one of the 100 rows once in
13 optimizer steps. The balanced policy uses four rows of each label per
full batch and two per label in the final batch. Candidate cross-entropy
uses the same mean-token scores as inference, with two forwards per row;
SFT uses one. Within each recipe, target-only and multilingual have matched
examples and update counts. Deterministic algorithms are enabled, with actual
adapter/RNG hashes, batch indices, and duplicate runs checked separately.

Run through Slurm in fresh output directories (edit task JSON outputs for a
repeat; existing run directories are rejected):

```bash
sbatch --job-name=cs577-causal --array=0-23%2 \
  --gres=gpu:nvidia_a30:1 --constraint=A30 \
  --cpus-per-task=4 --mem=40G --time=00:20:00 \
  --export=ALL,CS577_RUNNER=scripts/run_intervention_task.py \
  slurm/gemma_diagnostics.sbatch reports/gpu/interventions/factorial_tasks.json
# After all 24 runs finish, audit metrics and freeze a recipe:
python scripts/summarize_interventions.py
python scripts/analyze_decision_margins.py
MPLCONFIGDIR="$PWD/.cache/matplotlib" python scripts/plot_interventions.py
# A separately declared follow-up doubles the horizon for BOTH data conditions:
python scripts/prepare_longer_training.py
sbatch --job-name=cs577-longer --array=0-5%2 \
  --gres=gpu:nvidia_a30:1 --constraint=A30 \
  --cpus-per-task=4 --mem=40G --time=00:20:00 \
  --export=ALL,CS577_RUNNER=scripts/run_intervention_task.py \
  slurm/gemma_diagnostics.sbatch reports/gpu/interventions/longer_tasks.json
python scripts/summarize_longer_training.py  # after the six jobs finish
```

The six-epoch follow-up selects the recipe from all three factorial seeds;
its endpoint is epoch 6, with epochs 4/5 diagnostic only. Both stages use the
same dev idioms and are exploratory. The margin analysis includes oracle
threshold upper bounds calculated using evaluated labels; these are diagnostic
quantities, **not** calibrated or deployable accuracy estimates. All model
files and caches remain in the project directory.

The 24-run factorial is complete: multilingual dev paired accuracy improves
from 50.9% to 61.4% with candidate CE and random batches, while target-only at
that recipe reaches 64.9%. Balanced SFT gives target-only 71.9% and multilingual
59.6%. The independently tested complete-idiom sampler is worse for multilingual
(42.1%). See the [factorial table](reports/gpu/interventions/summary.csv) and
[paired-batch table](reports/gpu/interventions/paired/summary.csv).

Reproduce the separate paired-batch experiment with the same full-A30 Slurm
arguments above, `--array=0-5%2`, and
`reports/gpu/interventions/paired_tasks.json`. Then run:

```bash
python scripts/summarize_paired_batches.py
python scripts/audit_language_batches.py
```

Do not pool the independent MIG bridge results with these full-A30 method
comparisons: three repeats changed trajectories despite matching initialization
and deterministic settings. `scripts/check_intervention_repeats.py` verifies
and exports that diagnostic.

After all declared dev stages complete, the
[locked-test protocol](reports/gpu/interventions/final_test_protocol.json)
selects one common multilingual recipe, plus the best target-only recipe from
the same candidate set. It also retains the original and matched target-only
controls. Freeze the selection and exact checkpoint paths before test inference:

```bash
python scripts/prepare_locked_test.py
CS577_EVAL_LAST=$(python -c 'import json; print(len(json.load(open("reports/gpu/interventions/test_tasks.json")))-1)')
sbatch --job-name=cs577-locked-test --array="0-${CS577_EVAL_LAST}%2" \
  --gres=gpu:nvidia_a30:1 --constraint=A30 \
  --cpus-per-task=4 --mem=40G --time=00:20:00 \
  --export=ALL,CS577_RUNNER=scripts/evaluate_locked.py \
  slurm/gemma_diagnostics.sbatch reports/gpu/interventions/test_tasks.json
# After every evaluation task completes:
python scripts/summarize_locked_test.py
MPLCONFIGDIR="$PWD/.cache/matplotlib" python scripts/plot_locked_test.py
python scripts/enrich_locked_review.py  # pandas/pyarrow; uses the pinned source cache
python scripts/audit_intervention_artifacts.py  # standard library; no GPU/model needed
```

Each test task first reproduces its saved dev predictions after adapter reload;
any prediction change stops that task before test scoring. The original test
set was inspected earlier, so this final comparison remains exploratory and
does not justify further tuning on its outcomes.

### Team handoff

Alexander: the selected multilingual recipe is candidate CE with random
batches, LR `2e-4`, three epochs, rank 8 / alpha 16 / dropout .05, batch 8.
Retain balanced-SFT target-only as the stronger tested baseline. Both six epochs
and complete-idiom batching lowered multilingual dev performance on every seed.
Exact adapter paths are in the frozen
[test task list](reports/gpu/interventions/test_tasks.json).

Jason: the new [review queue with definitions](reports/gpu/interventions/test_error_review_with_definitions.csv)
contains all 38 test contexts and predictions against original, matched, and
dev-tuned target-only controls. The earlier
[archive review](reports/analysis/manual_review_with_definitions.csv) remains
available. Fill `review_category` and `reviewer_notes` in a copy because
regeneration replaces generated tables. Ke: report the multilingual improvement
alongside its remaining gap to stronger target-only controls; the evidence does
not establish reliable positive transfer.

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
