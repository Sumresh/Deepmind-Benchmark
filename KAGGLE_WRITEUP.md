# ExecProbe-v1: A Three-Task Benchmark for Executive Functions in Frontier LLMs

## Your Team
Solo submission — Software Engineer

---

## Problem Statement

Current AI benchmarks measure *what* models know, not *how* they think. A model that scores 90% on MMLU may still fail catastrophically when forced to override a habitual response, plan across multiple steps under working-memory pressure, or switch between two active rules without perseverating on the previous one. These failures are not knowledge gaps — they are failures of **executive function**: the set of cognitive control processes that govern goal-directed, flexible behavior.

Executive functions are among the most clinically significant cognitive abilities in humans. Damage to the prefrontal cortex — the seat of executive control — does not impair knowledge retrieval but devastates the ability to plan, inhibit impulses, and adapt to changing rules. Remarkably, this exact distinction is unmeasured in frontier LLM evaluation today. Models are tested on what they recall, rarely on whether they can *control* that recall appropriately.

This benchmark targets three core executive sub-abilities identified in the DeepMind cognitive taxonomy (Burnell et al., 2026):

- **Inhibitory control** — suppressing a well-practiced response when the governing rule changes
- **Goal-directed planning** — holding a goal in working memory and computing a multi-step path to it
- **Cognitive flexibility** — switching between two simultaneously active rules without perseveration errors

The central question this benchmark answers: *Do frontier models show the same pattern of executive function failure that humans show — and do they do so in a graded, difficulty-dependent way that distinguishes models from each other?*

---

## Task & Benchmark Construction

### Task 1 — Rule Override (Inhibitory Control)

The model is shown N "habit-forming" trials under Rule A (e.g. "if shape is circle → press"). After N trials, the prompt announces a rule change (Rule B: "if shape is circle → skip") and immediately presents a new trial with the same trigger shape. The correct response is the *new* rule's action.

The key failure mode being measured is **perseveration** — responding with the old habitual action despite the explicit rule-change notice. Difficulty (1–5) controls N, the number of habit-forming trials (2, 4, 6, 8, 10). At difficulty 5, the model has seen 10 consistent repetitions of the old rule before the override — maximizing the pull of habit.

Scoring captures not just accuracy but a binary **perseveration flag**: did the model produce the old-rule response on the override trial? This is a novel metric absent from all existing LLM benchmarks.

### Task 2 — Multi-Step Grid Planning

The model is shown a text-rendered grid (3×3 to 7×7) with a start cell (S), goal cell (G), and blocked cells (X). It must output the shortest valid move sequence as comma-separated directions (UP, DOWN, LEFT, RIGHT). Difficulty (1–5) controls grid size and obstacle count.

This task isolates two executive sub-components simultaneously: **working memory** (holding the grid state while computing moves) and **goal-directed planning** (inhibiting dead-end paths in favour of shortest-path choices). All grids are procedurally generated with a fixed seed and verified to have at least one valid path — ensuring unambiguous, verifiable answers.

Scoring accepts any valid shortest path (multiple may exist for the same grid), computed via BFS at score-time. This avoids penalising correct reasoning that takes a different-but-equally-valid route.

### Task 3 — Task Switching (Cognitive Flexibility)

The model is given two simultaneously active rules, each gated by a fabricated operator token:
- `[ZARN]` → respond with the COLOR of the presented shape
- `[VELO]` → respond with the SIZE of the presented shape

Each trial shows a cue token plus a stimulus (e.g. `[VELO]: red large triangle → ?`). The model sees N demonstration trials (with answers), then must answer a scored trial. Critically, the scored trial **always immediately follows a rule switch** — the condition where perseveration errors peak in human cognitive science research.

Difficulty (1–5) controls both trial count and switch frequency. The operator tokens (ZARN, VELO, QIPT, etc.) are fabricated nonsense strings that cannot appear in any training corpus — making this task fully contamination-safe. The scoring also records which rule the model applied, enabling post-hoc analysis of confusion type.

---

## Dataset

**Size:** 600 samples total (200 per task), balanced across 5 difficulty levels (40 per level per task).

**Generation:** All samples are procedurally generated using `generate_dataset.py` with `random.seed(42)` for full reproducibility. No external datasets are used. All stimuli are drawn from closed vocabularies (8 shapes, 8 colors, 2 sizes, 8 fabricated operators).

**Contamination safety:** Task 1 uses shape/action vocabulary that, while common, is combined in novel rule structures not present in training data. Task 2 grids are unique procedural instances. Task 3 uses fabricated operator tokens (ZARN, VELO, QIPT, MULF, DREV, SNOX, TIGL, PRAX) that have no semantic meaning and cannot exist in pre-training corpora.

**Answer format:** All tasks require single-word or comma-separated-word answers. This eliminates scoring ambiguity — a major criterion in the hackathon rubric. Exact-match scoring is applied throughout, with Task 2 accepting any valid shortest path.

**Schema:**

| Column | Type | Description |
|--------|------|-------------|
| id | string | Unique sample identifier |
| difficulty | int (1–5) | Difficulty level |
| prompt | string | Full prompt shown to the model |
| answer | string | Ground-truth expected response |
| (task-specific metadata) | varied | n_habit_trials, grid_size, is_switch_trial, etc. |

---

## Technical Details

### Implementation

The benchmark is implemented using the `kaggle-benchmarks` SDK. Each task is a subclass of `Task` with `load_samples()` and `score()` methods. The `score()` method returns a dict including task-specific diagnostic fields (perseveration flag, rule_applied, n_steps) in addition to the standard `score` float.

The benchmark runner (`benchmark.py`) wires all three tasks into a `Benchmark` object targeting the Gemini model family. A `DRY_RUN` flag allows local validation of the pipeline without consuming API quota.

### Scoring design

Task 1 and Task 3 use first-token exact match after lowercasing and stripping punctuation — robust to the common model habit of padding single-word answers with filler text. Task 2 uses regex extraction of the first valid direction sequence from the response, then checks membership in the BFS-computed set of all valid shortest paths.

### Reproducibility

Fixed random seed (`random.seed(42)`) throughout dataset generation. All datasets are committed as CSVs alongside the code, ensuring identical samples regardless of environment.

---

## Results, Insights, and Conclusions

*(To be filled in after running the benchmark. Template below.)*

**Accuracy by difficulty:** All three models are expected to show monotonically decreasing accuracy as difficulty increases — confirming the benchmark produces a meaningful performance gradient rather than a floor or ceiling effect.

**Key predicted finding — perseveration:** The perseveration rate in Task 1 is expected to *increase* with difficulty (habit depth), mirroring the human cognitive science literature on response inhibition. Models that maintain high accuracy even at difficulty 5 demonstrate stronger inhibitory control. Models that begin perseverating at difficulty 3–4 reveal a habit-override threshold.

**Key predicted finding — switch cost:** In Task 3, accuracy on switch trials is expected to be lower than on non-switch trials for all models — a pattern called the "switch cost" in cognitive psychology. The magnitude of this switch cost is a direct measure of cognitive flexibility.

**Model discrimination:** Because the three tasks probe distinct sub-abilities, models are expected to show *different* strengths and weaknesses — e.g. a model may show strong planning (Task 2) but poor inhibitory control (Task 1). This differential profile is exactly the kind of insight that flat benchmark scores cannot reveal, and is the primary novel contribution of this benchmark.

---

## Organizational Affiliations

None. Independent submission.

---

## References & Citations

1. Burnell, R., et al. (2026). *Measuring Progress Toward AGI: A Cognitive Framework*. Google DeepMind. https://storage.googleapis.com/deepmind-media/DeepMind.com/Blog/measuring-progress-toward-agi/measuring-progress-toward-agi-a-cognitive-framework.pdf

2. Miyake, A., et al. (2000). The unity and diversity of executive functions and their contributions to complex "frontal lobe" tasks. *Cognitive Psychology*, 41(1), 49–100.

3. Monsell, S. (2003). Task switching. *Trends in Cognitive Sciences*, 7(3), 134–140.

4. Diamond, A. (2013). Executive functions. *Annual Review of Psychology*, 64, 135–168.

5. Luria, A. R. (1966). *Higher Cortical Functions in Man*. Basic Books.

6. Kaggle Benchmarks platform: https://www.kaggle.com/benchmarks
