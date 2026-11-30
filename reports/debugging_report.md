# CS 577 debugging and error analysis

Prepared for Alexander, Jason, Ke, and Dinmukhamed, November 29, 2026.

For a self-contained notebook to share with the team, use
[CS577_Ke_Team_Update.ipynb](../CS577_Ke_Team_Update.ipynb). It embeds the
verified tables, figures, review queue, and the status of the newer additive study.

**Multilingual improved, but stable superiority over target-only was not established.**
The selected Javanese multilingual recipe raises controlled test paired accuracy
from **64.9% to 75.4%**. It equals the original archived target-only result
(75.4%), narrowly exceeds the fresh original-recipe target-only control (73.7%),
and remains below matched-recipe target-only (80.7%) and independently dev-tuned
target-only (82.5%). The +1.8-point lead over the fresh original control is only
one additional correct idiom–seed combination and has an interval crossing zero.

All **39 new training runs and 15 locked test evaluations are complete**.
All 165 metric files / 6,270 saved prediction records were checked. Primary
comparisons use full A30; three MIG runs are separate environment diagnostics.
No configuration or threshold was changed after the locked test began.

The archived experiment supports successful task adaptation, but does not
establish that replacing target examples with auxiliary languages improves
sentence disambiguation. The weak transfer result is not caused by an arithmetic
error in the saved metrics. Two implementation issues deserve attention before
new training: completion markers can silently reuse old settings, and development
and reloaded test adapters originally use different base-weight precision paths.
The first is now guarded. The second changed scores but flipped no predictions
in the two adapters tested on identical development examples; it does not
explain their observed transfer difference.

Six fresh GPU training pilots favored the existing `2e-4`, three-epoch
setting over `1e-4` and `5e-5` at the same budget. A subsequent **22-run**
multilingual mixture experiment did not find a stable improvement over fresh
target-only controls. The frozen 76% target mixture was 5.3 points below
target-only for UAE Arabic and 2.6 points below for Javanese on the additional
training seeds, evaluated on dev. The subsequent 24-run factorial improves
multilingual dev accuracy through batch and loss changes, but target-only
also improves; none of its four recipes has positive mean multilingual transfer.

### What the original results say

Mean paired accuracy across three training seeds; the untuned model has one run:

| Training | UAE sentence | Javanese sentence | UAE dialogue | Javanese dialogue |
| --- | ---: | ---: | ---: | ---: |
| Untuned | 10.0% | 0.0% | 15.0% | 0.0% |
| Target only | 81.7% | 75.4% | 83.3% | 49.1% |
| Target repetition | 81.7% | 71.9% | 88.3% | 54.4% |
| One auxiliary | 76.7% | 71.9% | 91.7% | 43.9% |
| Multilingual | 80.0% | 61.4% | 78.3% | 64.9% |

![Sentence and dialogue paired accuracy](paired_accuracy.png)

On sentence inputs, all eight original idiom-bootstrap intervals include zero.
For the largest difference, Javanese multilingual minus target-only, the estimate
is −14.0 percentage points with a 95% interval of [−28.1, +1.8]. This is eight
fewer correct idiom–seed combinations out of 57, not 57 independent test idioms.
There are only 19 Javanese and 20 UAE Arabic test idioms. The intervals condition
on these three training seeds and one split; they do not capture all training or
split uncertainty. “No demonstrated gain under this protocol” is supported;
“multilingual training never helps” is not.

Dialogue has a different pattern. Javanese multilingual is 15.8 points above
target-only, with an exploratory interval [−1.8, +33.3]. UAE one-auxiliary is
8.3 points above target-only, [1.7, 16.7]. These are additional comparisons, not
a replacement primary endpoint or a multiplicity-corrected discovery. Dialogue
replaces the original sentence with a separately authored dataset example; it
is not a controlled addition of context to the same sentence.

### Checks completed on the supplied artifacts

- Recomputed all **104** metric files, including paired accuracy, label recalls,
  balanced accuracy, macro-F1, invalid predictions, and pair counts. All match.
- All **4,030** predictions match the saved score argmax. The **78** test files
  in the separate prediction archive match their counterparts in the full archive.
- All **24** adapter weight files are distinct, finite, and contain nonzero text
  LoRA updates; their saved rank and alpha match the notebook. There is no sign
  of accidentally saving one adapter repeatedly or saving zero updates.
- All **24** training manifests contain 100 rows and 50 examples per label.
  Split IDs are disjoint; no normalized exact training sentence overlaps with
  held-out target sentences. Exact dialogue overlap is also zero. These checks
  do not rule out paraphrases or semantically equivalent idioms across languages.
- All **2,554** manifest row occurrences match the sentences and dialogues in
  the **10** pinned source parquet files. Their `type` labels agree with the
  literal/figurative filenames. No evidence of swapped labels was found.
- All **2,862** checked sentence/dialogue/idiom-only prompts tokenize consistently
  at both candidate-label boundaries. The longest is **131 tokens**, far below
  the 512-token guard. No prompt truncation is involved. The GPU completion-logit
  positions also match the corresponding full-forward positions within BF16
  numerical tolerance.
- All **507** idiom-only pairs have identical scores for their two readings.
  A deterministic classifier cannot assign both opposite labels to the same
  input. Thus 0% paired accuracy and 50% balanced accuracy are expected here.
  The 25% paired chance level applies to independent random predictions, not
  this deterministic identical-input ablation.

The audit is reproducible with `scripts/analyze_saved_runs.py` and
`scripts/audit_source.py`. Source hashes and full counts are in
[audit.json](analysis/audit.json) and [source_audit.json](analysis/source_audit.json).

### Why the transfer comparison is difficult

The design fixes examples and optimizer steps, not language exposure or token
budget. Target-only uses 50 distinct target idioms. Repetition uses the same
25-idiom core twice. Each auxiliary condition uses the core once, then 25
auxiliary idioms. This is a deliberate replacement experiment, not an additive
test of whether more multilingual data helps.
For the seed-17 Javanese pilot, sentence prompts total 6,599 tokens per epoch for
target-only and 6,277 for multilingual, a 4.9% difference. Both have 150 label
tokens per epoch. Token budgets are logged explicitly in the new runs.

The multilingual mix contains 50 target rows, 18 Syrian Arabic, 16 Sundanese,
and 16 Japanese. For Javanese, related-language exposure therefore falls from
50 Sundanese rows in the one-auxiliary condition to 16 in the multilingual
condition. Reduced target exposure, reduced related-language exposure, and
interference from the other languages are competing explanations. The current
grid does not separate them. Even the repetition control has twice the target
example exposures of an auxiliary condition.

The Javanese decline is concentrated in the figurative reading:

| Sentence recall | Target only | Multilingual |
| --- | ---: | ---: |
| Literal | 82.5% | 89.5% |
| Figurative | 93.0% | 70.2% |

This supports a condition-dependent decision shift, rather than uniform loss of
both readings. It does not prove that one auxiliary language causes the shift.
Development is also harder: Javanese target-only averages 52.6% paired on dev
and 75.4% on test. Do not interpret this dev/test difference as a training curve.

### Scoring configurations tested without retraining

The pinned tokenizer encodes `literal` as one token and `figurative` as two.
The notebook averages log probabilities across a label's tokens. That is a
defined length-normalized score, not the complete label's log probability.
We reconstructed summed sequence scores by multiplying each stored mean by its
verified token count. This leaves mean Javanese multilingual test paired accuracy
at **61.4%**, and target-only at **75.4%**. UAE untuned rises only from 10% to 15%.
Length normalization is worth documenting but does not explain the main result.
These scores omit an end-of-turn token, so neither variant is a probability of
generating the label followed by a completed answer.

A second experiment selected a decision threshold separately for each adapter
using **development data only**, from −4 to +4 in steps of 0.25. The objective
was paired accuracy, then balanced accuracy, then smallest absolute threshold.
The decision is figurative when `score(figurative) − score(literal) > threshold`.
Those fixed thresholds were then applied to the archived test scores:

| Condition | UAE original → calibrated | Javanese original → calibrated |
| --- | ---: | ---: |
| Target only | 81.7 → 85.0% | 75.4 → 78.9% |
| Target repetition | 81.7 → 85.0% | 71.9 → 70.2% |
| One auxiliary | 76.7 → 80.0% | 71.9 → 77.2% |
| Multilingual | 80.0 → 76.7% | 61.4 → 64.9% |

Calibration helps some runs and hurts others. It does not rescue multilingual
transfer. A 19-idiom development set also makes threshold selection noisy.
These are exploratory follow-ups after inspection of the original test results;
they are not a new untouched-test confirmation. Full run-level outcomes are in
[dev_threshold_experiment.csv](analysis/dev_threshold_experiment.csv) and
[sequence_score_experiment.csv](analysis/sequence_score_experiment.csv).

### Implementation findings for Alexander

1. **Changed hyperparameters could reuse old runs.** `run_experiments` skipped
   an adapter whenever `dev_complete.json` or `test_complete.json` existed.
   Changing `LR`, `EPOCHS`, or rank did not invalidate that marker. The notebook
   now rejects mismatched learning rate, batch size, epochs, or rank and offers
   `EXPERIMENT_TAG`. This checks those four fields; it does not retroactively
   authenticate the old files or catch every possible prompt/data change.
   The new pilot runner uses manifest/configuration fingerprints and refuses
   existing output directories.
2. **Reload precision differs from training.** The training path calls
   `prepare_model_for_kbit_training`, which freezes the base and upcasts
   nonquantized FP16/BF16 parameters. The original test path calls
   `PeftModel.from_pretrained` on a fresh low-precision base without this step.
   The GPU check evaluated both loading paths on the same 38 dev examples for
   each of two Javanese seed-17 adapters. **Zero of 76 predictions flipped**,
   although the maximum label-score changes were 0.428 for target-only and
   0.251 for multilingual. Both paths gave 57.9% paired for target-only and
   52.6% for multilingual. The matched target-only rerun differed from the
   Colab archive on one row (archived paired 63.2%); multilingual reproduced
   all archived predictions. The cause of that cross-environment difference
   is not isolated. It is not evidence that the precision-path difference
   caused the transfer drop. See the [GPU evidence](gpu/reload_check/reload_summary.csv).
   This upcasting behavior is documented in the [PEFT implementation](https://github.com/huggingface/peft/blob/main/src/peft/utils/other.py).
3. **Final epoch only.** The original log has training loss for each epoch but
   only final-epoch dev evaluation. Very low repetition training losses
   (about 0.001–0.002 for UAE Arabic) show fitting of the repeated examples;
   they do not show that extra epochs improve held-out performance. The new
   runner saves and evaluates every epoch and restores training mode after
   evaluation.
4. **Hardware metadata needs precision.** The archive records BF16 computation
   on a T4. PyTorch's default BF16 capability check can include emulation.
   The new loader asks for native BF16 support explicitly, records its environment,
   and otherwise selects FP16. Cross-hardware reruns should not be presented
   as bitwise reproductions of the Colab run.

### Error analysis for Jason

The [review queue with definitions](analysis/manual_review_with_definitions.csv)
contains all sentence examples missed by at least one of the 12 trained adapters
per target, ranked by repeat frequency. A few useful starting points:

| Idiom and reading | Wrong runs | Review focus |
| --- | ---: | --- |
| UAE `امسك العصا من النص`, figurative | 12/12 | Source gloss describes taking a neutral stance; sentence mentions a dispute. Check inflected wording and contextual interpretation. |
| UAE `على راسي`, figurative | 11/12 | Respect/readiness-to-serve expression. Inspect how the promise/request wording is understood. |
| Javanese `mambu kulit daging`, literal | 11/12 | Sentence explicitly concerns body odor after exercise; compare the figurative kinship gloss and literal plausibility with a speaker. |
| Javanese `nemu gudel`, figurative | 10/12 | Sentence concerns unexpectedly finding an important document. Confirm the idiomatic reading and sufficiency of the cue. |
| UAE `عمك أصمخ`, literal | 9/12 | Nonresponse could reflect deafness or figurative unresponsiveness. Ask a speaker whether context establishes the gold reading. |

These are review hypotheses, not corrected labels. Keep the gold data unchanged
and record ambiguity or annotation concerns separately. Useful categories are
weak contextual cue, culturally specific idiom knowledge, spelling/inflection,
literal plausibility, and possible label/context ambiguity. The queue includes
both sentence and dialogue and the source's idiom gloss for evidence.
The paired contribution table identifies which idioms account for each transfer
difference, instead of treating every error as a multilingual failure.

### Completed GPU training pilots

Six fresh Javanese seed-17 adapters were trained with the original manifests,
rank 8, alpha 16, dropout .05, effective batch 8, AdamW, and three epochs. Every
epoch was saved and evaluated on the same 19 development idioms. No test inputs
were evaluated by these new adapters. Final-epoch paired accuracy was:

| Learning rate | Target only | Multilingual | Mean across conditions |
| --- | ---: | ---: | ---: |
| `2e-4` | **73.7%** | **52.6%** | **63.2%** |
| `1e-4` | 47.4% | 42.1% | 44.7% |
| `5e-5` | 36.8% | 15.8% | 26.3% |

![Per-epoch development and training curves](gpu/pilots/learning_curves.png)

Among all nine common LR/epoch combinations, `2e-4` at epoch 3 also maximized
mean dev paired accuracy across the two conditions. The tie-breaking protocol
uses mean balanced accuracy, then fewer epochs, then lower LR. The original
setting therefore remains the choice supported by this small pilot; the tested
lower learning rates did not improve the transfer comparison.

Training loss alone would have hidden useful behavior. Multilingual `2e-4`
has the same 52.6% paired accuracy at epochs 2 and 3, but literal/figurative
recall shifts from 73.7%/73.7% to 94.7%/52.6%. Its loss falls from 0.468 to 0.217
while discrimination shifts toward literal. Retain per-reading recalls and
per-epoch evaluations even when paired accuracy is unchanged.

These runs are exploratory, with one seed and a small dev set. The fresh
target-only control reaches 73.7%, whereas the archived Colab seed-17 dev score
was 63.2%; this is a cross-environment retraining difference, not an improvement
caused by a changed learning rate. Comparing against the fresh matched control
is essential. Confirm a proposed new setting on seeds 29 and 43 before scaling.

Slurm jobs **496523** and **496524** completed on A30 6 GB slices in approximately
eight minutes each. Expandable allocation resolved the default allocator's
memory failure before the first epoch. Training and model inference ran on
Slurm workers. All **18** exported checkpoint metrics were recomputed from their
predictions. [Epoch metrics](gpu/pilots/epochs.csv),
[common-setting selection](gpu/pilots/selection.json), adapter configurations,
and predictions are preserved under `reports/gpu/`; trained weights remain in
the ignored `experiments/pilot_target_only_v2` and `experiments/pilot_multilingual_v2`
directories.

### Multilingual mixture follow-up

Ke's follow-up asks whether a smaller, more related auxiliary mixture can beat
the target-only control. The [protocol](gpu/mixtures/protocol.json), training
manifests, and selection code were committed as `09b71e9` before the screening
results were complete. This is an exploratory extension of the original
replacement experiment, using the same existing train/dev split.

All candidates retain three auxiliary languages. Counts below are **rows per
epoch**, with one literal and one figurative row per idiom. The related language
is Syrian Arabic for UAE Arabic, and Sundanese for Javanese.

| Candidate | Target rows | Related auxiliary | Each of the other two auxiliaries |
| --- | ---: | ---: | ---: |
| `multilingual_target76` | 76 | 12 | 6 |
| `multilingual_target88` | 88 | 8 | 2 |
| `multilingual_related50` | 50 | 38 | 6 |

Each manifest has 50 distinct complete pairs, 100 balanced rows, and retains
the original 25-pair target core. Additional target pairs come from that seed's
original target-only manifest. Related auxiliary pairs are sampled from the
union of the original one-auxiliary and multilingual manifests; the other
auxiliaries come from the original multilingual manifest. Sampling is nested
and deterministic. All 30 manifests reproduce byte-for-byte and pass exact
held-out idiom/text exclusion checks. This changes both exposure and sampled
idiom coverage; it does not isolate language relatedness alone.

Training keeps LR `2e-4`, three epochs, rank 8, alpha 16, dropout .05, and batch
8: 300 row presentations and 39 optimizer steps per run. Prompt token totals
are recorded but not fixed across language mixtures. Target-only and the original multilingual mixture are retrained as matched
controls. The seed-17 screen evaluates all three candidates in both targets;
one common mixture is selected by mean **epoch-3** dev paired accuracy, then
balanced accuracy, then the declared candidate order. Earlier epochs are
diagnostic only. The selected mixture is frozen before runs on seeds 29 and 43.
Those seeds check training stability on the **same 19 dev idioms per language**;
they are not an independent example holdout. No new adapter is evaluated on test.

The [composition table](gpu/mixtures/composition.csv) records exact counts and
manifest hashes. New adapters stay under `experiments/mixture_screen` and
`experiments/mixture_validation`; only small evidence files are tracked in Git.

Screening results, seed 17, epoch-3 **dev** paired accuracy:

| Training | UAE Arabic | Javanese | Mean |
| --- | ---: | ---: | ---: |
| Fresh target-only | 57.9% | 68.4% | 63.2% |
| Fresh original multilingual | 68.4% | 52.6% | 60.5% |
| 76% target multilingual | 63.2% | 52.6% | 57.9% |
| 88% target multilingual | 68.4% | 42.1% | 55.3% |
| 50% target, related-heavy | 68.4% | 47.4% | 57.9% |

The 76% mixture ties the related-heavy mixture on mean paired accuracy and
wins the predeclared balanced-accuracy tiebreak (78.9% versus 77.6%). It was
frozen in [selection.json](gpu/mixtures/selection.json), commit `f5980a0`, before
validation candidate runs. **Best among these candidates does not mean better
than baseline:** it is 5.3 points below the fresh target-only mean in the screen.

Validation on seeds **29 and 43**, keeping the selected mixture and epoch fixed:

| Training | UAE Arabic mean | Javanese mean |
| --- | ---: | ---: |
| Fresh target-only | 73.7% | 50.0% |
| Fresh original multilingual | 71.1% | 50.0% |
| Frozen 76% target multilingual | 68.4% | 47.4% |

| Target / seed | Target-only | Original multilingual | 76% target multilingual | Change vs target-only |
| --- | ---: | ---: | ---: | ---: |
| UAE / 29 | 73.7% | 68.4% | 73.7% | 0.0 pp |
| UAE / 43 | 73.7% | 73.7% | 63.2% | −10.5 pp |
| Javanese / 29 | 36.8% | 42.1% | 57.9% | +21.1 pp |
| Javanese / 43 | 63.2% | 57.9% | 36.8% | −26.3 pp |

![Multilingual mixture screen and additional-seed validation](gpu/mixtures/mixture_results.png)

The candidate wins one of four language/seed comparisons with target-only,
ties one, and loses two; its equal-weight mean change is **−3.9 pp**. Against
the original multilingual control it wins two and loses two, averaging
**−2.6 pp**. The isolated +21.1-point Javanese result cannot support a stable
improvement claim. The tested mixture changes should **not** replace the
original configuration on this evidence. This does not establish that other
multilingual training methods cannot help.

All **22 adapters and 66 checkpoint evaluations** completed; all 66 metrics
were independently recomputed from the saved predictions. There were 10 screen
runs and 12 additional-seed runs, all on A30 MIG GPUs through Slurm. No new
test evaluation was performed. [Validation metrics](gpu/mixtures/validation_summary.csv),
[per-seed comparisons](gpu/mixtures/validation_comparisons.csv), and
[per-idiom gains/losses](gpu/mixtures/validation_idiom_deltas.csv) are available
for Alexander and Jason. The descriptive idiom-bootstrap intervals all cross
zero; they reuse the screened dev idioms and hold the two seeds fixed, so they
are not independent confirmatory intervals.

Two diagnostics affect interpretation. First, the repeated seed-17 Javanese
target-only run finishes at 68.4%, versus 73.7% in the earlier LR pilot; the
original multilingual repeat remains at 52.6%. Train/dev hashes, pinned model,
core packages, GPU type, and dtype match, but the training trajectories differ.
The runner seeds the random generators but does not enable deterministic
PyTorch algorithms. The reason has not been isolated; do not attribute the one-idiom difference to
a hyperparameter improvement. See the [repeat comparison](gpu/mixtures/repeatability.csv)
and [configuration checks](gpu/mixtures/repeatability_checks.json).

Second, dataset-level balance does not ensure batch-level balance. Reconstructing
the exact shuffles shows that the new seed-17 mixtures finish epoch 2 with a
four-row, all-literal batch. The Javanese 76% run has literal recall 100% and
figurative recall 5.3% at that checkpoint, despite lower training loss. This is
an association, not proof that the last batch caused the collapse. The original
multilingual Javanese seed-29 run provides another example: its first epoch
predicts literal for every dev row after 11 of the final 12 training rows were
literal (including an all-literal eight-row batch). A subsequent
controlled experiment should compare label-balanced minibatches for **both**
target-only and multilingual, keeping the same 100 rows and 13 optimizer steps
per epoch. [Batch counts](gpu/mixtures/batch_label_counts.csv) are reproducible
with `scripts/audit_mixture_batches.py`. The present mixture experiment keeps
the original random-row batching throughout.

The Slurm runner, package pins, and reproduction commands are in the
[README](../README.md). All model files, caches, adapters, and job outputs stay
inside this project directory. Original artifacts are preserved. The team's
report should retain the original experiment as primary and label this work as
exploratory debugging with AI assistance and subsequent human verification.


### Controlled training interventions: completed 24-run factorial

This follow-up targets Javanese, where the original sentence decline was
largest. It changes training mechanics while preserving each original training
manifest, prompt, candidate labels, independent prediction rule, and dev split.
All four recipes are run for both target-only and multilingual at seeds 17,
29, and 43. The endpoint is epoch 3, not the best checkpoint for each seed.
LR remains `2e-4`, LoRA rank 8 / alpha 16 / dropout .05, with 100 rows and
13 optimizer updates per epoch. All 24 primary runs use full NVIDIA A30 GPUs.

The two factors are:

- **Batch construction:** the original random-row shuffle, or four literal
  and four figurative rows in each full batch, with two of each in the tail.
  Every row is presented exactly once each epoch in either policy.
- **Loss:** the original SFT loss on the correct label, or cross-entropy over
  the two candidate scores. For candidate score `s(c)`, equal to the mean
  token log probability used at inference, the new loss is
  `-s(correct) + logsumexp(s(literal), s(figurative))`. It directly trains the
  score comparison. It requires two forwards per row, versus one for SFT;
  target-only receives the same compute as multilingual within each recipe.

Mean **dev paired accuracy**, with the three individual seeds retained in
[summary.csv](gpu/interventions/summary.csv):

| Training recipe, 3 epochs | Target-only | Multilingual | Multilingual minus matched target-only |
| --- | ---: | ---: | ---: |
| SFT, random batches | 50.9% | 50.9% | 0.0 pp |
| SFT, balanced labels | 71.9% | 59.6% | −12.3 pp |
| Candidate CE, random batches | 64.9% | 61.4% | −3.5 pp |
| Candidate CE, balanced labels | 63.2% | 57.9% | −5.3 pp |

![Every seed in the controlled factorial](gpu/interventions/factorial_accuracy.png)

Balanced batching improves SFT multilingual by 8.8 points, but improves
SFT target-only by 21.1 points. Changing only the loss improves multilingual
by 10.5 points, with gains of 10.5, 15.8, and 5.3 points on the three seeds;
target-only improves by 14.0 points. These are useful training improvements,
but the multilingual data does not produce a positive mean transfer effect
under any of the four recipes. Combining both interventions is worse for
multilingual than either alone. The dev bootstrap interval for balanced-SFT
transfer is [−26.3, −1.8] points; the other three intervals cross zero. These
are descriptive intervals after exploratory tuning on only 19 dev idioms,
with the three training seeds fixed, not independent confirmatory tests.

The controls also weaken the simple last-batch explanation. Random-SFT
multilingual seed 29 predicts literal for every dev example at epoch 1.
With globally balanced batches it instead predicts figurative for every dev
example at epoch 1. Thus removing global batch-label imbalance is not sufficient
to prevent collapse. Candidate CE with random batches has three checkpoints
with zero recall for one class, despite improving all three final multilingual
results. See the [curves](gpu/interventions/factorial_epochs.png),
[stability diagnostics](gpu/interventions/stability.csv), and
[matched effects](gpu/interventions/paired_effects.csv).

Decision margins help distinguish the failure modes. An idiom has correct
relative ordering if its figurative sentence receives a higher figurative-minus-
literal score than its literal sentence. Original multilingual averages 82.5%
on this diagnostic, despite 50.9% paired accuracy; candidate CE reaches 84.2%
and 61.4%, respectively. Choosing one oracle threshold per adapter, shared across
its idioms, and averaging seeds gives 57.9% for original multilingual and 64.9%
for candidate CE on these same dev labels. Thus the CE improvement includes better separation under a
common threshold and better placement of the actual zero threshold; it is not
simply proof of acquiring substantially more idiom knowledge. These oracle
threshold values are diagnostic upper bounds using evaluated labels, **not**
deployable accuracy estimates. Headline results keep the original independent
argmax classifier. [Decision margins](gpu/interventions/decision_margins.csv)
include every checkpoint.

All **72** checkpoint metrics were recomputed from their predictions. All
training rows, 13-step epochs, actual batch-label counts, manifest hashes, and
dev row identities were checked. Adapter initialization and CPU/CUDA RNG hashes
match across all eight recipes/conditions within each seed. The frozen
[factorial selection](gpu/interventions/selection.json) chooses random batches
with candidate CE for the separately declared six-epoch follow-up; it was
committed before that follow-up was submitted. Complete-idiom batching is a
separate predeclared experiment and does not alter this selection rule.

A resource check also found substantial environment sensitivity. Three runs
were repeated on A30 MIG slices with the same initialization/RNG and batching.
Relative to full A30, final dev paired accuracy changed by +10.5 points for
seed-17 target-only SFT, 0.0 for seed-17 multilingual SFT, and +5.3 for seed-29
target-only balanced candidate CE. Earlier trajectories differ more, despite
PyTorch deterministic algorithms being enabled. GPU partition and allocated CPU
resources differed; this does not isolate a particular kernel or numerical cause,
nor explain the original within-environment multilingual decline. The MIG
results are kept **outside** every primary method comparison. Full A30 capacity
returned, so all primary runs retained the original hardware plan. See the
[bridge protocol](gpu/interventions/hardware_bridge_protocol.json),
[measured differences](gpu/interventions/repeatability.csv), and
[job history](gpu/interventions/job_history.json).


### Complete-idiom batching: a rejected follow-up

Global label balance still permits within-language imbalance in multilingual
updates. In seed 29, for example, the sum over batches/languages of
`abs(literal_count - figurative_count)` falls only from 142 to 128 over 300
row presentations when moving from random to globally balanced batches;
for target-only it falls from 68 to zero. We therefore tested complete idiom
pairs in each batch: four pairs per full batch, two in the tail, keeping
100 rows and 13 updates per epoch. This guarantees label balance separately
for every language in every update. Six additional SFT runs use both original
data conditions and all three seeds at the same LR and three-epoch endpoint.

| SFT batch policy | Target-only dev paired | Multilingual dev paired |
| --- | ---: | ---: |
| Original random | 50.9% | 50.9% |
| Global label balance | 71.9% | 59.6% |
| Complete idiom pairs | 61.4% | 42.1% |

The paired multilingual runs score 42.1%, 36.8%, and 47.4% on seeds 17, 29,
and 43: all worse than their original random-batch counterparts. This
intervention should **not** be adopted. Its multilingual figurative recall
rises to 82.5%, but literal recall falls to 52.6%; improving one reading alone
does not solve paired disambiguation. Complete pairing changes sample order,
within-idiom grouping, and language-label balance together, so this does not
prove language imbalance is helpful. It does show that enforcing these balance
constraints is not a sufficient fix under the tested SFT recipe.

All 18 additional checkpoint metrics were recomputed. The actual batch audit
covers **1,170 optimizer updates across 30 factorial/paired runs**, verifies
every paired batch's complete idioms and zero within-language label imbalance,
and checks identical initialization/RNG within seed across both experiments.
The [paired protocol](gpu/interventions/paired_protocol.json),
[results](gpu/interventions/paired/summary.csv),
[matched differences](gpu/interventions/paired/effects.csv), and
[batch audit](gpu/interventions/language_batch_summary.csv) retain the negative
results alongside the improvements.


### Training longer: lower training loss, worse development performance

The factorial selected random batches with candidate CE, before the
six-epoch follow-up began. Six new runs keep that recipe and both original
data conditions, doubling the budget for both sides from 300 to 600 row
presentations and from 39 to 78 optimizer updates. The endpoint was fixed
at epoch 6; epochs 4/5 were diagnostic.

| Candidate CE with random batches | Target-only dev paired | Multilingual dev paired |
| --- | ---: | ---: |
| Epoch 3 | 64.9% | 61.4% |
| Epoch 6 | 57.9% | 49.1% |

Multilingual declines on **all three seeds**: 63.2 → 42.1%, 63.2 → 52.6%,
and 57.9 → 52.6%, averaging −12.3 points. Target-only averages −7.0 points.
Mean training loss nevertheless falls from 0.448 to 0.051 for multilingual
and from 0.504 to 0.014 for target-only. This rules out assuming that the
three-epoch result simply needs more updates under this recipe. It supports
stopping earlier and tracking held-out performance, rather than optimizing
training loss alone. It does not prove every longer schedule or smaller LR
would fail.

![The complete six-epoch trajectories](gpu/interventions/longer_epochs.png)

The first three epochs of all six fresh runs **exactly reproduce** their
factorial references: identical losses, candidate scores, and predictions
across 18 checkpoints / 684 dev row predictions. Unlike the MIG bridge,
these comparisons hold the full-A30 execution configuration fixed. Thus
this duration comparison starts from verified identical trajectories.
All 36 checkpoint metrics were recomputed. See the
[duration effects](gpu/interventions/longer/duration_effects.csv),
[summary](gpu/interventions/longer/summary.csv), and
[repeatability check](gpu/interventions/longer/epoch3_repeatability.csv).

### Final selection and locked exploratory test

Selection and exact checkpoint paths were committed as `676c042` before
Slurm array 496734 was submitted. The final candidate set contains the four
three-epoch factorial recipes, complete-idiom SFT at three epochs, and the
frozen six-epoch CE recipe. The rule chooses one common recipe across seeds
by mean multilingual dev paired accuracy, then balanced accuracy, fewer
forward calls, and the declared identifier tiebreak. Target-only is also
allowed its own selection from the same candidate set.

The selected multilingual recipe is **candidate CE, random batches, LR
`2e-4`, three epochs, rank 8 / alpha 16 / dropout .05, batch 8**. Its matched
target-only control uses identical settings. The independently dev-selected
target-only recipe is **SFT with globally balanced labels, three epochs**.
The original random-SFT controls are retained. CE uses 600 training forwards
per run versus 300 for three-epoch SFT; rows and update counts match at
300 and 39. No threshold calibration or per-seed checkpoint selection is added.

The [locked protocol](gpu/interventions/final_test_protocol.json),
[selection and candidate ranking](gpu/interventions/final_test_selection.json),
and [checkpoint list](gpu/interventions/test_tasks.json) specify all 15
sentence-test evaluations. Each adapter must reproduce its saved dev
predictions after reload before test scoring. The original test set was
inspected before this debugging effort, so this remains exploratory;
no further model/configuration choice will use these new test outcomes.


All 15 test tasks completed, with **zero dev prediction flips and zero score
difference** after adapter reload. Their metrics were independently recomputed.
The locked test results are:

| Fresh full-A30 training | Seed 17 | Seed 29 | Seed 43 | Mean dev paired | Mean test paired |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original SFT, target-only | 78.9% | 73.7% | 68.4% | 50.9% | 73.7% |
| Original SFT, multilingual | 63.2% | 63.2% | 68.4% | 50.9% | 64.9% |
| Selected candidate CE, multilingual | 84.2% | 73.7% | 68.4% | 61.4% | 75.4% |
| Matched candidate CE, target-only | 73.7% | 84.2% | 84.2% | 64.9% | 80.7% |
| Dev-selected balanced SFT, target-only | 84.2% | 89.5% | 73.7% | 71.9% | 82.5% |

The three seed columns show **test** paired accuracy. All models use three
epochs and the original manifests. The original Colab archive remains a
historical result: its target-only/multilingual test means were 75.4%/61.4%.
The controlled estimate for the new loss uses fresh full-A30 controls and is
**+10.5 points** for multilingual; cross-environment archive differences are
not added to this estimate.

![Locked development and test comparison](gpu/interventions/locked_test_comparison.png)

| Selected multilingual versus… | Mean paired change | Descriptive 95% idiom-bootstrap interval | Seed outcomes |
| --- | ---: | ---: | --- |
| Original multilingual | +10.5 pp | [+1.8, +21.1] | 2 wins, 1 tie |
| Fresh original target-only | +1.8 pp | [−14.0, +15.8] | 1 win, 2 ties |
| Matched candidate-CE target-only | −5.3 pp | [−17.5, +5.3] | 1 win, 2 losses |
| Independently dev-tuned target-only | −7.0 pp | [−17.5, +5.3] | 1 tie, 2 losses |

These intervals resample the **19 test idioms**, averaging the same three
training seeds within each idiom. The 57 idiom–seed combinations are not 57
independent test idioms. Test inspection preceded this debugging study and
several exploratory comparisons were made, so even the positive improvement
interval is not a new confirmatory discovery. The goal of robustly beating
target-only remains unmet; there is a measured improvement to the multilingual
system without established positive transfer over a well-tuned target-only
system. [Full metrics](gpu/interventions/test_summary.csv) and
[comparisons](gpu/interventions/test_comparisons.csv) retain every seed.

### What the errors show, and the team handoff

Changing the loss raises multilingual test figurative recall from **77.2% to
87.7%**, while literal recall changes from **87.7% to 85.9%**. Across the 57
idiom–seed combinations, seven cases change from predicting literal for both
readings to getting both correct. One previously correct pair becomes
all-figurative, and one previously all-figurative pair becomes reversed. The
net gain is six correct pairs, from 37 to 43. This directly supports a reduction
in literal decision bias as part of the improvement. It does not identify a
particular harmful auxiliary language or establish that all remaining errors
come from score calibration.

Examples for Jason's review, reporting the number of seeds that get **both**
readings correct (out of three):

| Idiom | Source idiom definition (shortened) | Original multilingual | Selected multilingual | Dev-tuned target-only |
| --- | --- | ---: | ---: | ---: |
| `nututi layangan pedhot` | Wasting effort on unimportant things | 0/3 | 2/3 | 2/3 |
| `mangan ati` | Deep sadness or emotional pain | 2/3 | 3/3 | 1/3 |
| `alon-alon waton kelakon` | Patiently doing things to reach a goal | 2/3 | 1/3 | 3/3 |

For `mangan ati`, the selected multilingual model gets the figurative example
right on all three seeds, versus one for the tuned target-only model. For
`alon-alon waton kelakon`, the selected model misses the annotated literal
reading on two seeds, while the tuned target-only model gets it right on all
three. These are concrete gains and residual failures, not evidence that one
method wins on every idiom. Source definitions describe idiom meanings; they
are not independent judgments of the sentence labels. Native-speaker review
can assess ambiguity and context cues.

The [38-row review queue with definitions](gpu/interventions/test_error_review_with_definitions.csv)
contains source sentences, per-seed predictions for the original/matched/tuned
target-only controls and selected multilingual, correctness counts, and blank
review fields. The [per-idiom deltas](gpu/interventions/test_idiom_deltas.csv)
and [pair patterns](gpu/interventions/test_pair_patterns.csv) allow a complete
error accounting. Copy the review queue before filling human annotations,
since regeneration overwrites generated tables.

For **Alexander**, candidate CE with random batches at LR `2e-4`, three epochs,
rank 8 / alpha 16 / dropout .05 is the current improved multilingual recipe.
Keep the balanced-SFT target-only control in the comparison. Six epochs and
complete-idiom batching lowered multilingual dev performance in all three
seeds. Exact checkpoints are listed in the frozen test task file, and all
weights remain local under `experiments/`; the base model/cache remain under
`.cache/` in this project. The original notebook experiment is preserved;
its new bottom cells summarize and reload this follow-up evidence.

For **Ke**, the defensible report claim is: *training changes substantially
improve multilingual idiom disambiguation, but multilingual replacement does
not reliably beat target-only under the tested budget and data split.* The
original fixed-100-row design reduces target idiom coverage from 50 to 25
pairs and target presentations by half. This remains a data-design tradeoff;
these interventions do not isolate reduced target exposure from auxiliary
interference. The evidence supports optimization/decision-bias sensitivity,
rejects simple batch-balance and longer-training fixes, and preserves uncertainty
about the remaining transfer gap. The new experiments focus on Javanese and
do not establish the same effects for UAE Arabic.

The [completion audit](gpu/interventions/completion_audit.json) verifies 135
training checkpoint metrics plus 30 reload/test metric files, all finite scores,
all saved argmaxes, initialization equality within seed, and exact dev reloads.
It is reproducible without a GPU with
`python scripts/audit_intervention_artifacts.py`. All new predictions, metrics,
protocols, plots, and error-analysis tables are tracked in this branch; model
weights, caches, and credentials are excluded from Git.

## Full-target-coverage follow-up: 15 completed A40 runs

The fixed epoch-3 development endpoint is now complete for all three seeds.
These runs retain all 50 target idioms; they do **not** evaluate the test set.
All use candidate CE, random batches, LR `2e-4`, and full A40 GPUs. The four
150-row arms match 57 updates, 450 row presentations, initialization, and
per-update label counts. The 100-row target-only reference uses 39 updates.

| Recipe | Seed 17 | Seed 29 | Seed 43 | Mean dev paired accuracy |
| --- | ---: | ---: | ---: | ---: |
| Target-only, original 100 rows | 57.9% | 57.9% | 57.9% | 57.9% |
| Target-only repetition, 150 rows | 68.4% | 73.7% | 57.9% | 66.7% |
| Full target + original three auxiliary languages | 47.4% | 26.3% | 42.1% | 38.6% |
| Full target + Sundanese only | 68.4% | 68.4% | 73.7% | 70.2% |
| Two multilingual epochs, then one target-only epoch | 63.2% | 31.6% | 42.1% | 45.6% |

**Retaining the full target set is insufficient to fix the original multilingual
mixture.** It trails compute-matched target-only in every seed, by 28.1 percentage
points on average. The idiom-bootstrap descriptive interval is [−49.1, −8.8].
The target-only finishing epoch raises the multilingual mean by 7.0 points, but
still trails the compute-matched control by 21.1 points. Both curricula have
exactly identical scores and training losses through the first two epochs in
each seed, verifying that the final-epoch switch is the intended intervention.
Target exposure still differs: 450 target presentations in the repetition
control versus 300 in additive multilingual, so these comparisons do not
isolate every possible exposure effect.

**Sundanese-only auxiliary training has a small numerical lead:** 70.2% versus
66.7%, or +3.5 points, with descriptive interval [−5.3, +12.3]. Its seed-wise
differences are 0.0, −5.3, and +15.8 points. It also exceeds the 100-row reference
by 12.3 points. This is a bilingual related-language result on reused dev data,
not a robust victory for the original three-auxiliary multilingual method.
Changing auxiliary composition also changes the specific training examples;
these results cannot identify Japanese or Syrian Arabic as individually harmful.

### Error mechanism: a strong final-epoch figurative bias

Across 57 idiom–seed pairs, additive multilingual gets 22 pairs fully correct
and predicts **figurative for both readings in 32 pairs**. The matched target
control gets 38 pairs correct, with only nine all-figurative pairs. This is a
measured decision-pattern shift, rather than a metric computation error.

For seed 29, multilingual dev paired accuracy moves **5.3 → 68.4 → 26.3%**.
At epoch 3, figurative recall reaches 100%, while literal recall falls to 26.3%.
Training loss rises from 0.569 to 0.710 between epochs 2 and 3; this case should
not be described as monotonically decreasing training loss with overfitting.
The final checkpoint still orders the figurative context above the literal
context in 89.5% of idioms. An oracle common threshold raises paired accuracy
to 63.2%, below the matched target control's actual 73.7%. The oracle uses dev
labels and is only a diagnostic upper bound; it is neither a trained calibrator
nor an improvement to claim. Both decision offset and inadequate separation
can contribute, and changing a threshold alone does not account for the gap.

A fresh original-budget A40 target-only reference averages 57.9% dev, versus
64.9% for the earlier full-A30 reference. Initialization hashes match, but
predictions differ. Do not pool these hardware settings or attribute their
between-study difference to a training intervention. All primary comparisons
above use A40 controls from this same study.

The [audit](gpu/additive/audit.json) checks **45 checkpoint metrics and 1,710
prediction records**, all finite scores/argmaxes, matched batch label counts,
initialization, hardware/software, and exact shared curriculum prefixes.
[Exact results](gpu/additive/summary.csv), [contrasts](gpu/additive/comparisons.csv),
[decision margins](gpu/additive/decision_margins.csv),
[38-row dev review](gpu/additive/dev_error_review.csv), and
[final adapter paths](gpu/additive/checkpoints.csv) are available for the team.

![Full-target-coverage development results](gpu/additive/additive_comparison.png)

### Final planned follow-up: separated pretraining

A [fixed six-run protocol](gpu/staged/protocol.json) tests three auxiliary-only
warmup epochs followed by three full-target epochs, with a fresh AdamW optimizer
and target-stage LR `1e-4`. The matched target-only control uses target-core
warmup and the identical phase schedule, reset, update count, and label order.
The protocol was declared after inspecting the first two additive seeds;
its fixed endpoint is epoch-6 dev, with no new test evaluation or further
adaptive configuration search. All runs use full A40 and stay in this project.
All **six runs have completed with exit 0:0**. The fixed epoch-6 endpoint is:

| Staged recipe | Seed 17 | Seed 29 | Seed 43 | Mean dev paired |
| --- | ---: | ---: | ---: | ---: |
| Target-only warmup → full target | 36.8% | 73.7% | 57.9% | 56.1% |
| Auxiliary warmup → full target | 57.9% | 68.4% | 57.9% | **61.4%** |

**There is now a numerical gain against the same staged method:** +5.3 percentage
points. However, seed-wise differences are +21.1, −5.3, and 0.0; the descriptive
idiom-bootstrap interval is [−3.5, +14.0]. This is not a reliable cross-seed win.
Multilingual also exceeds the earlier 100-row target-only reference by +3.5 points,
but trails the stronger 150-row target-only control (66.7%) by **5.3 points**.
The stronger reference uses 57 updates versus 60 here; only the within-staged
comparison matches the complete optimizer schedule and update count exactly.

Compared with joint additive multilingual, separated training improves **38.6 →
61.4%**, with gains in all three seeds (+10.5, +42.1, +15.8 points). The package
jointly changes training order, optimizer reset, and target LR, so this cannot
identify which component caused the recovery. It also uses 60 rather than 57
updates despite identical row multiplicities. In every staged run, actual AdamW
state counters verify 21 warmup updates, an empty optimizer state before epoch 4,
and 39 new target-stage updates by the end. Initialization, shuffled batch indices,
and per-update label counts match within seed.

The staged comparison has **identical mean sentence balanced accuracy (75.4%)**
for both methods. Multilingual changes literal recall from 93.0% to 86.0% and
figurative recall from 57.9% to 64.9%. Across 57 idiom–seed pairs, target-only has
32 fully correct, 21 all-literal, one all-figurative, and three reversed pairs;
multilingual has 35 fully correct, 14 all-literal, two all-figurative, and six
reversed pairs. The paired-metric gain reflects a different distribution of
errors, not an increase in total correctly classified sentences.

The mean trajectory also cautions against selecting a convenient checkpoint:
**both methods reach 68.4% at epoch 5**, then fall to their declared epoch-6
endpoints. Target-only training loss drops from 0.233 to 0.081 while its paired
accuracy drops from 68.4% to 56.1%; multilingual loss drops from 0.387 to 0.304
while paired accuracy drops to 61.4%. This supports late-stage generalization
and decision-bias sensitivity in both methods. It does not establish that simply
stopping earlier gives multilingual an advantage over identically stopped target-only.

The [staged audit](gpu/staged/audit.json) verifies **36 metric files and 1,368
prediction records**, plus all resets and matched training controls. Combined
with the additive study, these are **21 completed A40 runs, 81 checkpoint metrics,
and 3,078 predictions**. [Exact results](gpu/staged/summary.csv),
[contrasts](gpu/staged/comparisons.csv), [dev review](gpu/staged/dev_error_review.csv),
and [adapter paths](gpu/staged/checkpoints.csv) are tracked. No test examples were
evaluated in either new study. The protocol is complete; no additional adaptive
configuration search was launched.

![Staged development results](gpu/staged/staged_comparison.png)

For the team: report the original CE improvement and the remaining stronger-baseline
gap together. The two positive exploratory leads are Sundanese-only auxiliary
training (+3.5 points over matched-budget target-only) and separated multilingual
pretraining (+5.3 over identically staged target-only). Neither is consistent
across seeds or a fresh held-out confirmation. A robust claim that multilingual
beats the strongest same-loss target-only baseline remains unsupported.
