# Improving Agentless: Rank-Aware Localization and Evidence-Guided Patch Selection

This repository contains our research project extending **Agentless**, an agentless approach for automated program repair on SWE-bench.

The project investigates whether improvements to Agentless's **fault localization** and **patch selection** stages can improve the reliability of automated program repair.

Our work is based on the original [Agentless](https://github.com/OpenAutoCoder/Agentless) implementation and the SWE-bench Lite benchmark.

---

## 📌 About the Project

**Agentless** is an agentless approach to automated software engineering that follows three main phases:

1. **Localization** — identify the files, code elements, and edit locations relevant to an issue.
2. **Repair** — generate multiple candidate patches.
3. **Patch Validation and Selection** — validate candidate patches and select a final patch.

The original Agentless localization process uses both **LLM-based localization** and **embedding-based retrieval** and combines their results to identify suspicious files.

This project investigates two modifications to this pipeline:

### 1. Rank-Aware Fault Localization

The original Agentless file-level localization combines LLM and embedding results using occurrence-based voting.

We investigate replacing this voting mechanism with **Reciprocal Rank Fusion (RRF)** so that the relative position of a file within each retrieval source is taken into account.

The RRF implementation is maintained separately in `agentless/fl/combine_rrf.py`, preserving the original `agentless/fl/combine.py` implementation for baseline reproduction.

### 2. Evidence-Guided Patch Re-Ranking

The original Agentless pipeline generates multiple candidate patches and uses validation results to assist in selecting the final patch.

We investigate an **evidence-guided patch selection approach** that combines test-based candidate filtering with semantic evaluation of the issue–patch relationship.

The original majority-vote selection strategy remains available as the baseline, while semantic selection provides an alternative for ranking validated candidate patches.

---

## 🎯 Research Questions

### RQ1 — Can rank-aware fusion improve Agentless's file-level localization?

We examine whether replacing Agentless's current occurrence-based voting approach with **Reciprocal Rank Fusion (RRF)** can better combine the ranked results from LLM and embedding-based localization and identify the correct source files.

### RQ2 — Can evidence-guided patch selection improve patch selection?

We examine whether using **test evidence and semantic evaluation of candidate patches** can select better patches than Agentless's existing majority-vote selection strategy.

---

## 🔬 Experimental Pipeline

The modified Agentless pipeline is structured as follows:

```text
                    SWE-bench Issue
                          │
                          ▼
              ┌─────────────────────┐
              │ File-Level          │
              │ Localization        │
              └──────────┬──────────┘
                         │
             ┌───────────┴───────────┐
             ▼                       ▼
       LLM Localization       Embedding Retrieval
             │                       │
             └───────────┬───────────┘
                         ▼
              ┌─────────────────────┐
              │ Reciprocal Rank     │
              │ Fusion (RRF)        │
              └──────────┬──────────┘
                         │
                         ▼
              Related Element
                 Localization
                         │
                         ▼
              Fine-Grained Edit
                 Localization
                         │
                         ▼
              Candidate Patch
                  Generation
                         │
                         ▼
                Patch Validation
                         │
             ┌───────────┴───────────┐
             ▼                       ▼
       Test Evidence         Semantic Evaluation
             │                       │
             └───────────┬───────────┘
                         ▼
              Evidence-Guided
               Patch Selection
                         │
                         ▼
                    Final Patch
```

The original Agentless pipeline and majority-vote selection are retained for comparison.

---

## ⚙️ Setup

Clone the repository and create the environment:

```bash
git clone <your-repository-url>
cd <your-repository-name>

conda create -n agentless-project python=3.11
conda activate agentless-project

pip install -r requirements.txt
export PYTHONPATH=$PYTHONPATH:$(pwd)
```

Alternatively, an existing Python virtual environment can be used.

Set the OpenAI API key required by the Agentless pipeline and semantic evaluator:

```bash
export OPENAI_API_KEY="your_api_key"
```

Docker is required for executing the SWE-bench evaluation harness.

---

## 🧪 Experimental Implementation

### RQ1 – Comparing Occurrence-Based Voting with RRF

The original Agentless implementation uses occurrence-based voting to combine file-level localization results.

A separate RRF implementation was introduced to perform rank-aware fusion without modifying the original baseline.

The RRF score for a candidate file is calculated as:

\[
RRF(file)=\sum_r \frac{1}{k+rank(file,r)}
\]

where \(k\) is the ranking constant and \(rank(file,r)\) represents the position of the file in each retrieval source.

The final configuration uses:

- `top_n = 3` independently for each source.
- `k = 60`.
- Equal weights for LLM and embedding rankings.
- Deterministic tie-breaking for reproducibility.

Run the RRF implementation using:

```bash
python agentless/fl/combine_rrf.py \
    --retrieval_loc_file results/swe-bench-lite/retrievel_embedding/retrieve_locs.jsonl \
    --model_loc_file results/swe-bench-lite/file_level/loc_outputs.jsonl \
    --top_n 3 \
    --output_folder results/swe-bench-lite/file_level_combined_rrf
```

The primary output is `combined_locs.jsonl`, which retains the `found_files` structure expected by downstream localization.

Per-file RRF scores are stored separately in `combined_locs_rrf_debug.jsonl`.

Evaluate localization using:

```bash
python evaluation/evaluate_file_localization.py \
    --predictions results/swe-bench-lite/file_level_combined_rrf/combined_locs.jsonl \
    --output evaluation/file_localization_rrf_results.csv
```

### RQ1 – Localization Results

The experiment was conducted on 300 SWE-bench Lite instances using the existing LLM and embedding localization outputs.

| Method | Recall@3 |
|---|---:|
| Agentless baseline voting | **80.67%** |
| RRF (top_n=3, k=60) | **81.00%** |

RRF improved Recall@3 by **0.33 percentage points**.

An additional weighted-RRF sweep was performed by varying the LLM contribution (\(\alpha\)) from 0.50 to 0.90 while keeping `top_n=3` and `k=60`.

| LLM Weight (\(\alpha\)) | Recall@3 |
|---|---:|
| 0.50 | **81.00%** |
| 0.55–0.90 | 80.67% |

Equal-weight RRF achieved the best result. Increasing the contribution of the LLM ranking did not improve localization performance.

Therefore, standard equal-weight RRF with `top_n=3` and `k=60` was selected as the final RQ1 configuration.

---

### RQ2 – Comparing Majority Voting with Semantic Patch Selection

The original majority-vote selector remains the default implementation.

An optional semantic selection strategy was added to `agentless/repair/rerank.py`.

The approach:

1. Applies existing regression and reproduction test-based filtering.
2. Uses the existing fallback behavior when reproduction filtering does not identify a passing candidate.
3. Normalizes and deduplicates candidate patches.
4. Evaluates each distinct candidate against the issue description using a language model.
5. Assigns a semantic score from 1 to 5, accompanied by a short technical rationale.
6. Selects the highest-scoring candidate, breaking ties using vote count and candidate generation order.

Semantic scoring is used only to rank candidates that survive the test-based filtering process. It does not replace test evidence or combine test results and semantic scores into a numerical weighted score.

#### Running Semantic Patch Selection

The semantic selector is executed after candidate patches have been generated, normalized, and validated.

```bash
python -m agentless.repair.rerank \
    --patch_folder experiments/repair/rrf_repair_sample_1_test10,experiments/repair/rrf_repair_sample_2_test10,experiments/repair/rrf_repair_sample_3_test10,experiments/repair/rrf_repair_sample_4_test10 \
    --num_samples 40 \
    --deduplicate \
    --regression \
    --reproduction \
    --selection_strategy semantic \
    --semantic_model gpt-4o-mini-2024-07-18 \
    --output_file experiments/repair/all_preds_semantic.jsonl
```

The configured model backend must be accessible with valid credentials.

The final predictions retain the standard Agentless prediction JSONL format.

Semantic scores and technical rationales are written to a separate sidecar file, `all_preds_semantic_scores.jsonl`, by default. A different location can be specified using `--semantic_scores_file`.

To run the original majority-vote selector for comparison, omit `--selection_strategy` or explicitly set it to `majority`.

---

## 📊 Final Evaluation – SWE-bench Lite

### Objective

The localization and patch selection experiments evaluate improvements at individual stages of the Agentless pipeline.

The final evaluation investigates whether these modifications translate into better **end-to-end issue resolution performance**.

For this purpose, the official SWE-bench Lite evaluation harness is used to evaluate the final generated patches against their corresponding GitHub issues.

Unlike Recall@3, which measures whether the correct source file appears among the top three predictions, SWE-bench evaluates whether the selected patch successfully resolves the issue according to its designated tests.

### Evaluation Configurations

Three configurations are compared:

| Experiment | Configuration | Prediction file |
|---|---|---|
| E1 | Original Agentless baseline | `experiments/selection/all_preds_baseline.jsonl` |
| E2 | RRF localization + majority voting | `experiments/selection/all_preds_majority.jsonl` |
| E3 | RRF localization + semantic selection | `experiments/selection/all_preds_semantic.jsonl` |

Each configuration is evaluated independently using the official SWE-bench Lite test split.

Separate run identifiers are used to prevent previously cached evaluation results from being reused across experiments.

### Evaluation Procedure

For each issue, the SWE-bench harness:

1. Checks out the repository at the benchmark-specified base commit.
2. Attempts to apply the generated patch.
3. Executes the designated tests inside Docker.
4. Verifies that the required `FAIL_TO_PASS` tests pass.
5. Checks that the existing `PASS_TO_PASS` regression tests continue to pass.

A patch is considered resolved only when it satisfies the benchmark's evaluation criteria.

The primary evaluation metric is the **Resolution Rate**, calculated as:

**Resolution Rate (%) = (Resolved Issues / Total Issues) × 100**

The intended evaluation dataset contains 300 instances. The actual evaluated count and any infrastructure failures will be reported alongside the results.

### Running the Evaluations

First, ensure that Docker Desktop is running and SWE-bench is installed in the active Python environment.

**E1 – Original Agentless Baseline**

```bash
PYTHONPATH=. ./.venv/bin/python -m swebench.harness.run_evaluation \
    --dataset_name princeton-nlp/SWE-bench_Lite \
    --split test \
    --predictions_path experiments/selection/all_preds_baseline.jsonl \
    --max_workers 2 \
    --run_id agentless_baseline
```

**E2 – RRF + Majority Voting**

```bash
PYTHONPATH=. ./.venv/bin/python -m swebench.harness.run_evaluation \
    --dataset_name princeton-nlp/SWE-bench_Lite \
    --split test \
    --predictions_path experiments/selection/all_preds_majority.jsonl \
    --max_workers 2 \
    --run_id agentless_rrf_majority_e2
```

**E3 – RRF + Semantic Selection**

```bash
PYTHONPATH=. ./.venv/bin/python -m swebench.harness.run_evaluation \
    --dataset_name princeton-nlp/SWE-bench_Lite \
    --split test \
    --predictions_path experiments/selection/all_preds_semantic.jsonl \
    --max_workers 2 \
    --run_id agentless_rrf_semantic_e3
```

The evaluation results are stored in the corresponding directories under `logs/run_evaluation/`. Each instance has an individual `report.json` containing its resolution status and test execution details. Aggregate evaluation reports are generated after each run completes.

### Final Results

All three configurations were evaluated on the 300-instance SWE-bench Lite test set.

| Experiment | Resolved Issues | Unresolved Issues | Errors / Not Evaluated | Resolution Rate |
|---|---:|---:|---:|---:|
| E1 – Original Agentless | 96 | 193 | 11 | 32.00% |
| E2 – RRF + Majority Voting | 104 | 187 | 9 | 34.67% |
| E3 – RRF + Semantic Selection | 116 | 174 | 10 | 38.67% |

Aggregate result files:

- **E2 – RRF + Majority Voting:** `logs/run_evaluation/agentless_rrf_majority_e2/results.json`
- **E3 – RRF + Semantic Selection:** `logs/run_evaluation/agentless_rrf_semantic_e3/results.json`

Per-instance reports are in each run's `agentless/` subdirectory.

The resolution rate is calculated as:

```text
Resolution Rate = (Resolved Issues / 300) × 100
```


### Discussion

The end-to-end evaluation shows improvements in issue resolution for both proposed configurations compared with the original Agentless baseline.

**E2 – RRF + Majority Voting:** Replacing occurrence-based localization voting with Reciprocal Rank Fusion increased the number of resolved issues from 96 to 104, corresponding to an improvement of 2.67 percentage points in resolution rate. This indicates that combining ranked localization results can help identify relevant files and improve downstream patch generation.

**E3 – RRF + Semantic Selection:** Incorporating semantic patch selection alongside RRF localization achieved the best result, resolving 116 issues with a resolution rate of 38.67%. This represents 12 additional resolved issues compared with E2 and 20 additional resolved issues compared with the original baseline.

Overall, the results suggest that rank-aware localization and semantic patch selection can complement each other in improving Agentless's end-to-end repair performance. The semantic selection strategy provides the largest improvement among the evaluated configurations.

The remaining unresolved instances and evaluation errors also highlight that successful software repair depends on more than localization and patch selection, with patch quality and evaluation reliability continuing to influence the final outcome.

---

## 📚 Dataset

Experiments are conducted using **[SWE-bench Lite](https://www.swebench.com/)**.

The benchmark contains real-world software engineering issues from open-source repositories. Reference patches and associated test specifications are used for evaluating file-level localization and final patch resolution.

The original Agentless repository also provides classifications and artifacts associated with SWE-bench Lite.

