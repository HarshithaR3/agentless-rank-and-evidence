import argparse
import json
import logging
import os
from collections import Counter
from pathlib import Path

from datasets import load_dataset

from agentless.util.model import make_model
from agentless.util.postprocess_data import normalize_patch
from agentless.util.utils import load_json, load_jsonl

execution_results = dict()


def _load_results(args):
    global execution_results

    roots = [Path(folder) for folder in args.patch_folder.split(",")]

    intervals = [(0, int(args.num_samples / len(roots)) - 1) for _ in range(len(roots))]

    interval = intervals[0]
    for i in range(interval[0], interval[1] + 1):
        for _, root in enumerate(roots):
            patches = load_jsonl(root / f"output_{i}_normalized.jsonl")
            print(
                f"Loaded {len(patches)} patches from {root / f'output_{i}_normalized.jsonl'}"
            )
            if args.regression:
                regression_test_results = load_jsonl(
                    root / f"output_{i}_regression_test_results.jsonl"
                )
            if args.reproduction:
                reproduction_test_results = load_jsonl(
                    root / f"output_{i}_reproduction_test_results.jsonl"
                )

            for patch in patches[:]:
                if args.regression:
                    regression_test_result = [
                        x
                        for x in regression_test_results
                        if x["instance_id"] == patch["instance_id"]
                    ][0].get("regression", [0] * 10000)
                    regression_test_result = len(regression_test_result)
                else:
                    regression_test_result = 0

                if args.reproduction:
                    if (
                        len(
                            [
                                x
                                for x in reproduction_test_results
                                if x["instance_id"] == patch["instance_id"]
                            ]
                        )
                        == 1
                    ):
                        reproduction_test_result = [
                            x
                            for x in reproduction_test_results
                            if x["instance_id"] == patch["instance_id"]
                        ][0].get("reproduction", False)
                    else:
                        reproduction_test_result = False
                else:
                    reproduction_test_result = True

                execution_results.setdefault(patch["instance_id"], []).append(
                    {
                        "normalized_patch": patch["normalized_patch"].strip(),
                        "patch": patch["model_patch"],
                        "regression_test_result": regression_test_result,
                        "reproduction_test_result": reproduction_test_result,
                    }
                )


def get_sample(instance_id, sample_id) -> tuple[str, bool]:
    """Returns the diff and pass status."""
    return execution_results[instance_id][sample_id]


def get_all_patches(instance_id, num_samples, deduplicate) -> list[str]:
    """Returns all unique patches."""
    patches = [execution_results[instance_id][i]["patch"] for i in range(num_samples)]
    if deduplicate:
        patch_keys = [
            execution_results[instance_id][i]["normalized_patch"]
            for i in range(num_samples)
        ]
    else:
        patch_keys = [
            execution_results[instance_id][i]["patch"] for i in range(num_samples)
        ]
    unique_patches = set()
    patch_ids = []
    for i in range(num_samples):
        patch_key = patch_keys[i].strip()
        if patch_key and patch_key not in unique_patches:
            unique_patches.add(patch_key)
            patch_ids.append(i)
    return [(id, patches[id]) for id in patch_ids]


def get_all_patches_num(instance_id, num_samples, deduplicate) -> list[str]:
    """Returns all unique patches with number."""
    # print(f"{len(execution_results)}")
    patches = [execution_results[instance_id][i]["patch"] for i in range(num_samples)]
    if deduplicate:
        patch_keys = [
            execution_results[instance_id][i]["normalized_patch"]
            for i in range(num_samples)
        ]
    else:
        patch_keys = [
            execution_results[instance_id][i]["patch"] for i in range(num_samples)
        ]
    unique_patches = {}
    total_patch_num = {}
    patch_ids = []
    for i in range(num_samples):
        if patch_keys[i] and patch_keys[i] not in unique_patches:
            unique_patches[patch_keys[i]] = i
            patch_ids.append(i)
            total_patch_num[i] = 0
        if patch_keys[i]:
            total_patch_num[unique_patches[patch_keys[i]]] += 1

    return [(id, patches[id], total_patch_num[id]) for id in patch_ids]


class SetEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, set):
            return list(obj)
        return json.JSONEncoder.default(self, obj)


def modified_length(normalized_patch):
    changed_length = 0

    for line in normalized_patch.splitlines():
        if len(line) > 3 and (line.startswith("---") or line.startswith("+++")):
            continue

        if line.startswith("-"):
            changed_length += 1
        if line.startswith("+"):
            changed_length += 1

    assert changed_length != 0

    return changed_length


def get_candidate_ids(patch_keys, regression_tests, reproduction_tests, args):
    """Apply the existing test-evidence filtering rules to candidate patches."""
    min_tests = min(regression_tests)
    regression_passed = [count == min_tests for count in regression_tests]

    if args.regression and not args.reproduction:
        return [
            i
            for i, patch_key in enumerate(patch_keys)
            if patch_key.strip() and regression_passed[i]
        ]
    if args.reproduction:
        patch_ids = [
            i
            for i, patch_key in enumerate(patch_keys)
            if patch_key.strip() and regression_passed[i] and reproduction_tests[i]
        ]
        if not patch_ids:
            patch_ids = [
                i
                for i, patch_key in enumerate(patch_keys)
                if patch_key.strip() and regression_passed[i]
            ]
        return patch_ids
    return [i for i, patch_key in enumerate(patch_keys) if patch_key.strip()]


def score_patch(issue_statement, patch, evaluator):
    prompt = f"""Evaluate how well this patch addresses the issue.

Issue:
{issue_statement}

Candidate patch:
{patch}

Score from 1 to 5:
1 = unrelated or incorrect
3 = partially addresses the issue
5 = directly and completely addresses the issue

Return only valid JSON with this shape:
{{"score": 1, "rationale": "brief explanation"}}
"""
    responses = evaluator.codegen(prompt.strip(), num_samples=1)
    if (
        not responses
        or not isinstance(responses[0], dict)
        or not isinstance(responses[0].get("response"), str)
    ):
        raise ValueError("Semantic evaluator returned no text response")

    try:
        result = json.loads(responses[0]["response"])
    except json.JSONDecodeError as exc:
        raise ValueError("Semantic evaluator returned invalid JSON") from exc

    if not isinstance(result, dict):
        raise ValueError("Semantic evaluator response must be a JSON object")

    score = result.get("score")
    if isinstance(score, bool) or not isinstance(score, int) or not 1 <= score <= 5:
        raise ValueError(f"Semantic evaluator returned invalid score: {score!r}")

    rationale = result.get("rationale", "")
    if not isinstance(rationale, str):
        raise ValueError("Semantic evaluator rationale must be a string")
    return score, rationale


def majority_voting(args):

    with open(args.output_file, "w") as f:

        for instance_id in execution_results:
            if len(execution_results[instance_id]) < args.num_samples:
                print(
                    f"There were only {len(execution_results[instance_id])} patches for {instance_id} instead of the full {args.num_samples}"
                )

            patch_keys = [
                execution_results[instance_id][i]["normalized_patch"]
                for i in range(len(execution_results[instance_id]))
            ]
            regression_tests = [
                execution_results[instance_id][i]["regression_test_result"]
                for i in range(len(execution_results[instance_id]))
            ]

            reproduction_tests = [
                execution_results[instance_id][i]["reproduction_test_result"]
                for i in range(len(execution_results[instance_id]))
            ]
            raw_patches = [
                execution_results[instance_id][i]["patch"]
                for i in range(len(execution_results[instance_id]))
            ]

            patch_ids = get_candidate_ids(
                patch_keys, regression_tests, reproduction_tests, args
            )

            if not patch_ids:
                # just vote on all patches
                if not all([x.strip() == "" for x in raw_patches]) and not all(
                    [x.strip() == "" for x in patch_keys]
                ):
                    vote = Counter()
                    first_appear_idx = dict()
                    valid_indices = []
                    for i in range(len(execution_results[instance_id])):
                        sample = get_sample(instance_id, i)
                        patch_key = sample["normalized_patch"]
                        if patch_key != "":
                            valid_indices.append(i)
                            vote[patch_key] += 1
                            if patch_key not in first_appear_idx:
                                first_appear_idx[patch_key] = i
                    maj_selected_id = max(
                        valid_indices,
                        key=lambda i: (
                            vote[patch_keys[i]],
                            -first_appear_idx[patch_keys[i]],
                        ),
                    )
                    patch = get_sample(instance_id, maj_selected_id)["patch"]
                    result = {
                        "model_name_or_path": "agentless",
                        "instance_id": instance_id,
                        "model_patch": patch,
                    }
                else:
                    print(f"No raw patches valid for {instance_id}")
                    result = {
                        "model_name_or_path": "agentless",
                        "instance_id": instance_id,
                        "model_patch": "",
                    }
                f.write(json.dumps(result) + "\n")
                continue

            vote = Counter()
            first_appear_idx = dict()
            changed_length_idx = dict()
            for i in patch_ids:
                sample = get_sample(instance_id, i)
                patch_key, patch = sample["normalized_patch"], sample["patch"]
                vote[patch_key] += 1
                if patch_key not in first_appear_idx:
                    first_appear_idx[patch_key] = i
                    changed_length_idx[patch_key] = modified_length(patch_key)

            maj_selected_id = max(
                patch_ids,
                key=lambda i: (vote[patch_keys[i]], -first_appear_idx[patch_keys[i]]),
            )

            if args.target is not None and instance_id == args.target:
                for patch in vote:
                    print(
                        "=" * 20,
                        vote[patch],
                        "=" * 20,
                    )
                    print(patch)
                    print("=" * 50)

            sample = get_sample(instance_id, maj_selected_id)
            result = {
                "model_name_or_path": "agentless",
                "instance_id": instance_id,
                "model_patch": sample["patch"],
            }

            f.write(json.dumps(result) + "\n")


def semantic_selection(args):
    dataset = load_dataset(args.dataset, split="test")
    issue_statements = {
        row["instance_id"]: row["problem_statement"] for row in dataset
    }
    evaluator = make_model(
        model=args.semantic_model,
        backend=args.semantic_backend,
        logger=logging.getLogger(__name__),
        max_tokens=256,
        temperature=0,
    )

    output_path = Path(args.output_file)
    scores_path = (
        Path(args.semantic_scores_file)
        if args.semantic_scores_file
        else output_path.with_name(f"{output_path.stem}_scores.jsonl")
    )
    if output_path.resolve() == scores_path.resolve():
        raise ValueError("Prediction and semantic score output files must differ")

    with open(output_path, "w", encoding="utf-8") as predictions_file, open(
        scores_path, "w", encoding="utf-8"
    ) as scores_file:
        for instance_id, samples in execution_results.items():
            if instance_id not in issue_statements:
                raise ValueError(
                    f"Issue {instance_id!r} is missing from dataset {args.dataset!r}"
                )

            patch_keys = [sample["normalized_patch"] for sample in samples]
            regression_tests = [
                sample["regression_test_result"] for sample in samples
            ]
            reproduction_tests = [
                sample["reproduction_test_result"] for sample in samples
            ]
            patch_ids = get_candidate_ids(
                patch_keys, regression_tests, reproduction_tests, args
            )

            used_fallback = False
            if not patch_ids:
                raw_patches = [sample["patch"] for sample in samples]
                if not all(patch.strip() == "" for patch in raw_patches) and not all(
                    patch_key.strip() == "" for patch_key in patch_keys
                ):
                    patch_ids = [
                        i for i, patch_key in enumerate(patch_keys) if patch_key.strip()
                    ]
                    used_fallback = True
                else:
                    predictions_file.write(
                        json.dumps(
                            {
                                "model_name_or_path": "agentless",
                                "instance_id": instance_id,
                                "model_patch": "",
                            }
                        )
                        + "\n"
                    )
                    continue

            patch_groups = {}
            for sample_id in patch_ids:
                patch_groups.setdefault(patch_keys[sample_id], []).append(sample_id)

            scored_candidates = {}
            for patch_key, sample_ids in patch_groups.items():
                representative_id = sample_ids[0]
                representative = samples[representative_id]
                score, rationale = score_patch(
                    issue_statements[instance_id],
                    representative["patch"],
                    evaluator,
                )
                scored_candidates[patch_key] = {
                    "sample_ids": sample_ids,
                    "score": score,
                    "rationale": rationale,
                }

            winning_patch_key = max(
                scored_candidates,
                key=lambda patch_key: (
                    scored_candidates[patch_key]["score"],
                    len(scored_candidates[patch_key]["sample_ids"]),
                    -scored_candidates[patch_key]["sample_ids"][0],
                ),
            )
            winning_sample_id = scored_candidates[winning_patch_key]["sample_ids"][0]
            predictions_file.write(
                json.dumps(
                    {
                        "model_name_or_path": "agentless",
                        "instance_id": instance_id,
                        "model_patch": samples[winning_sample_id]["patch"],
                    }
                )
                + "\n"
            )

            for patch_key, candidate in scored_candidates.items():
                representative_id = candidate["sample_ids"][0]
                scores_file.write(
                    json.dumps(
                        {
                            "instance_id": instance_id,
                            "normalized_patch": patch_key,
                            "representative_sample_index": representative_id,
                            "vote_count": len(candidate["sample_ids"]),
                            "regression_failures": samples[representative_id][
                                "regression_test_result"
                            ],
                            "reproduction_passed": samples[representative_id][
                                "reproduction_test_result"
                            ],
                            "semantic_score": candidate["score"],
                            "rationale": candidate["rationale"],
                            "selected": patch_key == winning_patch_key,
                            "used_test_fallback": used_fallback,
                        }
                    )
                    + "\n"
                )


def normalize_patches(args):
    # separate the patch folders
    output_folders = [Path(folder) for folder in args.patch_folder.split(",")]
    num_folders = len(output_folders)
    selected_ids = list(range(int(args.num_samples / num_folders)))

    for output_folder in output_folders:
        for i in selected_ids:
            if os.path.exists(output_folder / f"output_{i}_normalized.jsonl"):
                # skip
                continue
            patches = load_jsonl(output_folder / f"output_{i}_processed.jsonl")
            for d in patches:
                instance_id = d["instance_id"]
                patch = d["model_patch"]
                original_file_content = d["original_file_content"]
                new_file_content = d["new_file_content"]
                edited_files = d["edited_files"]
                normalized_patch = normalize_patch(
                    instance_id,
                    patch,
                    original_file_content,
                    new_file_content,
                    edited_files,
                )
                d["normalized_patch"] = normalized_patch
            with open(output_folder / f"output_{i}_normalized.jsonl", "w") as f:
                for d in patches:
                    f.write(json.dumps(d) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--patch_folder", type=str)
    parser.add_argument("--target", type=str, default=None)
    parser.add_argument("--num_samples", type=int, default=11)
    parser.add_argument("--deduplicate", action="store_true")
    parser.add_argument("--regression", action="store_true")
    parser.add_argument("--reproduction", action="store_true")
    parser.add_argument(
        "--selection_strategy",
        choices=["majority", "semantic"],
        default="semantic",
        help="Patch selection strategy; semantic uses the semantic model to select the best patch, while majority preserves the original behavior.",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="princeton-nlp/SWE-bench_Lite",
        choices=["princeton-nlp/SWE-bench_Lite", "princeton-nlp/SWE-bench_Verified"],
    )
    parser.add_argument("--semantic_model", type=str, default="gpt-4o-mini-2024-07-18")
    parser.add_argument(
        "--semantic_backend",
        type=str,
        default="openai",
        choices=["openai", "deepseek", "anthropic"],
    )
    parser.add_argument(
        "--semantic_scores_file",
        type=str,
        help="Optional JSONL output path for semantic scores and rationales.",
    )
    parser.add_argument("--output_file", type=str, default="all_preds.jsonl")
    args = parser.parse_args()

    # first normalize
    normalize_patches(args)
    # then load results
    _load_results(args)
    # then select the final patch
    if args.selection_strategy == "semantic":
        semantic_selection(args)
    else:
        majority_voting(args)


if __name__ == "__main__":
    main()
