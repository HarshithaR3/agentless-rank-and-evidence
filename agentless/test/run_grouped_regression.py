"""Run grouped regression patches using only verified, existing SWE-bench images."""

from __future__ import annotations

import argparse
import csv
import contextvars
import hashlib
import json
import re
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import docker
import docker.errors
from swebench.harness.constants import (
    DOCKER_USER,
    FAIL_TO_PASS,
    KEY_INSTANCE_ID,
    KEY_MODEL,
    KEY_PREDICTION,
    LOG_REPORT,
    MAP_REPO_VERSION_TO_SPECS,
    PASS_TO_PASS,
    RUN_EVALUATION_LOG_DIR,
)
from swebench.harness.run_evaluation import run_instance
import swebench.harness.run_evaluation as swebench_run_evaluation
from swebench.harness.utils import load_swebench_dataset

from agentless.test.run_tests import make_regression_spec

EXPECTED_REPAIR_DIRS = (
    "rrf_repair_sample_1_300",
    "rrf_repair_sample_2_300",
    "rrf_repair_sample_3_300",
    "rrf_repair_sample_4_300",
)
EXPECTED_OUTPUT_INDICES = range(10)
EXPECTED_ISSUE_COUNT = 147
EXPECTED_PATCH_COUNT = 5605
MODEL_NAME = "test"
_CONTAINER_RUN_CONTEXT: contextvars.ContextVar[dict[str, Any] | None] = (
    contextvars.ContextVar("grouped_regression_container_context", default=None)
)


@dataclass(frozen=True)
class PatchRun:
    source: Path
    repair_directory: str
    output_index: int
    instance_id: str
    patch: str
    patch_sha256: str
    run_id: str


class ImageIntegrityError(RuntimeError):
    """The preverified local image no longer matches the audit inventory."""


class ContainerCleanupError(RuntimeError):
    """A temporary evaluation container could not be removed safely."""


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object in {path}:{line_number}.")
            rows.append(row)
    return rows


def safe_component(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-.")


def make_run_id(
    repair_directory: str,
    output_index: int,
    instance_id: str,
    patch_sha256: str,
) -> str:
    """Give each source patch its own deterministic SWE-bench report namespace."""
    run_id = (
        f"grouped-regression-{safe_component(repair_directory)}"
        f"-output-{output_index}-{safe_component(instance_id)}-{patch_sha256}"
    )
    if len(f"sweb.eval.{instance_id}.{run_id}") > 255:
        raise ValueError(f"Generated Docker container name is too long: {run_id}")
    return run_id


def load_image_inventory(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if len(rows) != EXPECTED_ISSUE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_ISSUE_COUNT} rows in the verified image inventory; "
            f"found {len(rows)}."
        )

    inventory = {}
    seen_tags = set()
    for row in rows:
        issue_id = row.get("issue_id", "")
        tag = row.get("tag", "")
        if row.get("classification") != "Verified reusable":
            raise ValueError(f"Inventory row is not verified reusable: {tag}")
        if not issue_id or issue_id in inventory:
            raise ValueError(f"Missing or duplicate issue ID in image inventory: {issue_id}")
        if not tag.startswith("sweb.eval.") or tag in seen_tags:
            raise ValueError(f"Unexpected or duplicate evaluation image tag: {tag}")
        if not row.get("image_id", "").startswith("sha256:"):
            raise ValueError(f"Missing full image ID for {tag}.")
        if not row.get("expected_base_commit") or not row.get("actual_head"):
            raise ValueError(f"Missing base-commit verification for {tag}.")
        if row["actual_head"] != row["expected_base_commit"]:
            raise ValueError(f"Inventory base-commit mismatch for {tag}.")
        inventory[issue_id] = row
        seen_tags.add(tag)
    return inventory


def verify_local_images(
    inventory: dict[str, dict[str, str]],
    client: docker.DockerClient,
    instances: dict[str, dict[str, Any]],
    test_specs: dict[str, Any],
) -> None:
    """Fail closed unless every audited tag still names the audited local image."""
    mismatches = []
    for issue_id, row in sorted(inventory.items()):
        tag = row["tag"]
        spec = test_specs[issue_id]
        if spec.instance_image_key != tag:
            mismatches.append(
                f"{issue_id}: expected SWE-bench tag {spec.instance_image_key}, "
                f"inventory has {tag}"
            )
            continue
        if instances[issue_id]["base_commit"] != row["expected_base_commit"]:
            mismatches.append(f"{issue_id}: dataset base commit differs from inventory")
            continue
        try:
            image = client.images.get(tag)
        except docker.errors.ImageNotFound:
            mismatches.append(f"{tag}: image is missing")
            continue
        image.reload()
        architecture = image.attrs.get("Architecture")
        operating_system = image.attrs.get("Os")
        expected_architecture = {
            "arm64": "arm64",
            "x86_64": "amd64",
        }[spec.arch]
        if image.id != row["image_id"]:
            mismatches.append(
                f"{tag}: image ID changed (expected {row['image_id']}, got {image.id})"
            )
        elif operating_system != "linux" or architecture != expected_architecture:
            mismatches.append(
                f"{tag}: expected linux/{expected_architecture}, "
                f"got {operating_system}/{architecture}"
            )
    if mismatches:
        raise ImageIntegrityError(
            "Verified evaluation-image preflight failed; no patch evaluations were "
            "started:\n" + "\n".join(mismatches)
        )


def load_patch_plan(
    repair_dirs: list[Path], selected_issue_ids: set[str]
) -> list[PatchRun]:
    if len(repair_dirs) != len(EXPECTED_REPAIR_DIRS):
        raise ValueError(
            f"Exactly {len(EXPECTED_REPAIR_DIRS)} repair directories are required."
        )
    if tuple(path.name for path in repair_dirs) != EXPECTED_REPAIR_DIRS:
        raise ValueError(
            "Repair directories must be supplied in this order: "
            + ", ".join(EXPECTED_REPAIR_DIRS)
        )

    reference_ids = None
    patches = []
    for repair_dir in repair_dirs:
        if not repair_dir.is_dir():
            raise FileNotFoundError(f"Repair directory does not exist: {repair_dir}")
        expected_files = {
            repair_dir / f"output_{index}_processed.jsonl"
            for index in EXPECTED_OUTPUT_INDICES
        }
        actual_files = set(repair_dir.glob("output_*_processed.jsonl"))
        if actual_files != expected_files:
            missing = sorted(str(path) for path in expected_files - actual_files)
            extra = sorted(str(path) for path in actual_files - expected_files)
            raise ValueError(
                f"Unexpected processed-file set in {repair_dir}; "
                f"missing={missing}, extra={extra}"
            )

        for output_index in EXPECTED_OUTPUT_INDICES:
            path = repair_dir / f"output_{output_index}_processed.jsonl"
            rows = load_jsonl(path)
            file_ids = []
            seen = set()
            for row in rows:
                issue_id = row.get(KEY_INSTANCE_ID)
                if not isinstance(issue_id, str) or not issue_id:
                    raise ValueError(f"Missing instance_id in {path}.")
                if issue_id in seen:
                    raise ValueError(f"Duplicate issue ID {issue_id} in {path}.")
                seen.add(issue_id)
                file_ids.append(issue_id)
                if "model_patch" not in row or not isinstance(row["model_patch"], str):
                    raise ValueError(
                        f"Expected a string model_patch for {issue_id} in {path}."
                    )

            if len(file_ids) != 300:
                raise ValueError(f"Expected 300 rows in {path}; found {len(file_ids)}.")
            if reference_ids is None:
                reference_ids = set(file_ids)
            elif set(file_ids) != reference_ids:
                missing = sorted(reference_ids - set(file_ids))
                unexpected = sorted(set(file_ids) - reference_ids)
                raise ValueError(
                    f"Issue coverage differs in {path}; "
                    f"missing={missing}, unexpected={unexpected}"
                )

            for row in rows:
                issue_id = row[KEY_INSTANCE_ID]
                if issue_id not in selected_issue_ids:
                    continue
                patch = row["model_patch"]
                patch_hash = hashlib.sha256(patch.encode("utf-8")).hexdigest()
                run_id = make_run_id(
                    repair_dir.name, output_index, issue_id, patch_hash
                )
                patches.append(
                    PatchRun(
                        source=path.resolve(),
                        repair_directory=repair_dir.name,
                        output_index=output_index,
                        instance_id=issue_id,
                        patch=patch,
                        patch_sha256=patch_hash,
                        run_id=run_id,
                    )
                )

    if reference_ids is None or len(reference_ids) != 300:
        raise ValueError("Prediction files do not cover the expected 300 issue IDs.")
    if not selected_issue_ids <= reference_ids:
        raise ValueError(
            "Verified image inventory contains issues missing from prediction files: "
            + ", ".join(sorted(selected_issue_ids - reference_ids))
        )
    if len(patches) != EXPECTED_ISSUE_COUNT * 40:
        raise ValueError(
            f"Expected {EXPECTED_ISSUE_COUNT * 40} selected patch records; "
            f"found {len(patches)}."
        )
    run_ids = [patch.run_id for patch in patches]
    if len(run_ids) != len(set(run_ids)):
        raise ValueError("Generated run IDs are not unique.")
    return sorted(
        patches,
        key=lambda patch: (
            patch.instance_id,
            EXPECTED_REPAIR_DIRS.index(patch.repair_directory),
            patch.output_index,
        ),
    )


def read_regression_tests(path: Path) -> dict[str, list[str]]:
    tests_by_issue = {}
    for row in load_jsonl(path):
        issue_id = row.get(KEY_INSTANCE_ID)
        tests = row.get("tests_passing_in_original_repo")
        if not isinstance(issue_id, str) or not isinstance(tests, list):
            raise ValueError(f"Invalid regression-test entry in {path}: {row!r}")
        if not all(isinstance(test, str) for test in tests):
            raise ValueError(f"Regression tests must be strings for {issue_id}.")
        if issue_id in tests_by_issue:
            if tests_by_issue[issue_id] != tests:
                raise ValueError(
                    f"Conflicting duplicate regression-test entries for {issue_id}."
                )
            continue
        tests_by_issue[issue_id] = tests
    return tests_by_issue


def build_test_specs(
    inventory: dict[str, dict[str, str]],
    regression_tests: dict[str, list[str]],
    dataset_name: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    dataset_rows = load_swebench_dataset(dataset_name, "test")
    dataset = {row[KEY_INSTANCE_ID]: dict(row) for row in dataset_rows}
    if len(dataset) != len(dataset_rows):
        raise ValueError("SWE-bench dataset contains duplicate instance IDs.")

    instances = {}
    test_specs = {}
    for issue_id, inventory_row in sorted(inventory.items()):
        if issue_id not in dataset:
            raise ValueError(f"{issue_id} is missing from SWE-bench Lite.")
        if issue_id not in regression_tests:
            raise ValueError(f"No selected regression tests for {issue_id}.")
        instance = dict(dataset[issue_id])
        if instance["base_commit"] != inventory_row["expected_base_commit"]:
            raise ValueError(
                f"Dataset base commit for {issue_id} differs from verified inventory."
            )
        instance[FAIL_TO_PASS] = "[]"
        instance[PASS_TO_PASS] = json.dumps(regression_tests[issue_id])
        instances[issue_id] = instance
        test_specs[issue_id] = make_regression_spec(instance)
    return instances, test_specs


def get_report_paths(patch: PatchRun) -> tuple[Path, Path, Path]:
    report_dir = (
        RUN_EVALUATION_LOG_DIR
        / patch.run_id
        / MODEL_NAME
        / patch.instance_id
    )
    return (
        report_dir / LOG_REPORT,
        report_dir / "patch.diff",
        report_dir / "test_output.txt",
    )


def validate_report_schema(
    report: Any, patch: PatchRun, regression_tests: list[str]
) -> dict[str, Any]:
    if not isinstance(report, dict) or set(report) != {patch.instance_id}:
        raise ValueError(f"Invalid SWE-bench report issue key for run {patch.run_id}.")
    result = report[patch.instance_id]
    required = {
        "patch_is_None",
        "patch_exists",
        "patch_successfully_applied",
        "resolved",
        "tests_status",
    }
    if not isinstance(result, dict) or not required <= result.keys():
        raise ValueError(f"Invalid SWE-bench report schema for run {patch.run_id}.")
    for key in ("patch_is_None", "patch_exists", "patch_successfully_applied", "resolved"):
        if not isinstance(result[key], bool):
            raise ValueError(f"Invalid {key} value in report for {patch.run_id}.")
    if result["patch_is_None"] or not result["patch_exists"]:
        raise ValueError(f"Report does not represent a non-empty patch: {patch.run_id}.")

    test_status = result["tests_status"]
    if not isinstance(test_status, dict):
        raise ValueError(f"Missing test status in report for {patch.run_id}.")
    statuses = test_status.get(PASS_TO_PASS)
    if not isinstance(statuses, dict):
        raise ValueError(f"Missing {PASS_TO_PASS} report section for {patch.run_id}.")
    successes = statuses.get("success")
    failures = statuses.get("failure")
    if not isinstance(successes, list) or not isinstance(failures, list):
        raise ValueError(f"Invalid {PASS_TO_PASS} report lists for {patch.run_id}.")
    if Counter(successes + failures) != Counter(regression_tests):
        raise ValueError(
            f"Report test list does not match the selected regression tests for "
            f"{patch.run_id}."
        )
    if set(successes) & set(failures):
        raise ValueError(f"A test is both passed and failed in {patch.run_id}.")
    return result


def existing_report(
    patch: PatchRun, regression_tests: list[str]
) -> dict[str, Any] | None:
    report_path, patch_path, _ = get_report_paths(patch)
    if not report_path.exists():
        return None
    if not patch_path.is_file():
        raise ValueError(
            f"Cannot verify existing report without its SWE-bench patch file: "
            f"{patch_path}"
        )
    existing_patch = patch_path.read_bytes()
    expected_patch = patch.patch.encode("utf-8")
    if existing_patch != expected_patch:
        raise ValueError(
            f"Existing report patch does not match this source patch: {report_path}"
        )
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid existing SWE-bench report: {report_path}") from exc
    return validate_report_schema(report, patch, regression_tests)


def assert_expected_image(
    client: docker.DockerClient,
    patch: PatchRun,
    inventory_row: dict[str, str],
) -> str:
    try:
        image = client.images.get(inventory_row["tag"])
    except docker.errors.ImageNotFound as exc:
        raise ImageIntegrityError(
            f"Evaluation image disappeared during the batch: {inventory_row['tag']}"
        ) from exc
    if image.id != inventory_row["image_id"]:
        raise ImageIntegrityError(
            f"Evaluation image changed during the batch: {inventory_row['tag']} "
            f"(expected {inventory_row['image_id']}, got {image.id})"
        )
    return image.id


def remove_stale_container(
    client: docker.DockerClient,
    test_spec: Any,
    run_id: str,
    expected_image_id: str,
) -> None:
    container_name = test_spec.get_instance_container_name(run_id)
    try:
        container = client.containers.get(container_name)
    except docker.errors.NotFound:
        return
    container.reload()
    if container.attrs.get("Image") != expected_image_id:
        raise RuntimeError(
            f"Refusing to remove unrelated container {container_name}: "
            f"its image ID does not match the verified evaluation image."
        )
    if container.status == "running":
        raise RuntimeError(
            f"Container {container_name} is already running; refusing to interfere."
        )
    container.remove(force=True)


def run_with_existing_image_only(
    test_spec: Any,
    prediction: dict[str, str],
    client: docker.DockerClient,
    run_id: str,
    expected_image_id: str,
    timeout: int,
) -> Any:
    """Use SWE-bench with a thread-local, existing-image-only container factory."""
    created_containers = []
    context = {
        "test_spec": test_spec,
        "expected_image_id": expected_image_id,
        "created_containers": created_containers,
    }
    token = _CONTAINER_RUN_CONTEXT.set(context)
    try:
        return run_instance(
            test_spec,
            prediction,
            False,
            False,
            client,
            run_id,
            timeout,
        )
    finally:
        _CONTAINER_RUN_CONTEXT.reset(token)
        cleanup_errors = []
        for container in created_containers:
            try:
                container.reload()
            except docker.errors.NotFound:
                continue
            try:
                if container.status == "running":
                    container.stop(timeout=10)
                container.remove(force=True)
            except docker.errors.NotFound:
                pass
            except Exception as exc:
                cleanup_errors.append(f"{container.id}: {type(exc).__name__}: {exc}")
        if cleanup_errors:
            raise ContainerCleanupError(
                "Could not remove temporary evaluation container(s): "
                + "; ".join(cleanup_errors)
            )


def _build_container_from_verified_image(
    spec: Any,
    client: docker.DockerClient,
    run_id: str,
    logger: Any,
    nocache: bool,
    force_rebuild: bool = False,
) -> Any:
    """Thread-safe replacement that can only create from an audited local image."""
    context = _CONTAINER_RUN_CONTEXT.get()
    if context is None:
        raise RuntimeError("No verified-image context for SWE-bench container creation.")
    if nocache or force_rebuild:
        raise RuntimeError("Image build and rebuild options are forbidden.")
    test_spec = context["test_spec"]
    if spec.instance_image_key != test_spec.instance_image_key:
        raise RuntimeError("SWE-bench requested an unexpected evaluation image.")
    image_id = assert_expected_image(
        client,
        PatchRun(
            source=Path("."),
            repair_directory="",
            output_index=0,
            instance_id=spec.instance_id,
            patch="",
            patch_sha256="",
            run_id=run_id,
        ),
        {"tag": spec.instance_image_key, "image_id": context["expected_image_id"]},
    )
    config = MAP_REPO_VERSION_TO_SPECS[spec.repo][spec.version]
    user = "nonroot" if config.get("execute_test_as_nonroot", False) else DOCKER_USER
    container = client.containers.create(
        image=image_id,
        name=spec.get_instance_container_name(run_id),
        user=user,
        detach=True,
        command="tail -f /dev/null",
        nano_cpus=config.get("nano_cpus"),
        platform=spec.platform,
    )
    context["created_containers"].append(container)
    return container


def report_failure_names(report: dict[str, Any]) -> list[str]:
    return report["tests_status"][PASS_TO_PASS]["failure"]


def run_batch(
    patches: list[PatchRun],
    inventory: dict[str, dict[str, str]],
    tests_by_issue: dict[str, list[str]],
    test_specs: dict[str, Any],
    client: docker.DockerClient,
    timeout: int,
    dry_run: bool,
    workers: int = 1,
) -> dict[str, int]:
    if workers < 1:
        raise ValueError("workers must be at least 1.")
    counts = Counter()
    issue_patch_counts = Counter(
        patch.instance_id for patch in patches if patch.patch.strip()
    )
    empty_counts = Counter(
        patch.instance_id for patch in patches if not patch.patch.strip()
    )

    print(f"Selected issues: {len(inventory)}")
    print(f"Patch records: {len(patches)}")
    print(f"Non-empty patch evaluations expected: {sum(issue_patch_counts.values())}")
    print(f"Empty patches skipped: {sum(empty_counts.values())}")
    print("Non-empty patches per issue:")
    for issue_id in sorted(inventory):
        print(
            f"  {issue_id}: {issue_patch_counts[issue_id]} non-empty, "
            f"{empty_counts[issue_id]} empty"
        )

    if sum(issue_patch_counts.values()) != EXPECTED_PATCH_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_PATCH_COUNT} non-empty patches; "
            f"found {sum(issue_patch_counts.values())}."
        )
    if len(issue_patch_counts) != EXPECTED_ISSUE_COUNT:
        raise ValueError(
            f"Expected patches for {EXPECTED_ISSUE_COUNT} issues; "
            f"found {len(issue_patch_counts)}."
        )
    if sum(empty_counts.values()) != 275:
        raise ValueError(
            f"Expected 275 empty patches among verified issues; "
            f"found {sum(empty_counts.values())}."
        )

    pending_count = 0
    previously_completed_run_ids = set()
    for patch in patches:
        if not patch.patch.strip():
            counts["skipped_empty"] += 1
            continue
        saved = existing_report(patch, tests_by_issue[patch.instance_id])
        if saved is not None:
            counts["reused"] += 1
            previously_completed_run_ids.add(patch.run_id)
            if saved["resolved"]:
                counts["passed"] += 1
            else:
                counts["regression_failed"] += 1
            continue
        pending_count += 1
    print(f"Already completed with matching reports: {counts['reused']}")
    print(f"Evaluations pending: {pending_count}")
    if dry_run:
        if patches:
            example = next(patch for patch in patches if patch.patch.strip())
            report_path, _, _ = get_report_paths(example)
            print(f"Example run ID: {example.run_id}")
            print(f"Example report: {report_path}")
        print("Dry run: no test containers created and no reports written.")
        return dict(counts)

    pending_patches = [
        patch
        for patch in patches
        if patch.patch.strip()
        and existing_report(patch, tests_by_issue[patch.instance_id]) is None
    ]

    def evaluate_patch(patch: PatchRun) -> tuple[PatchRun, Any, Path]:
        inventory_row = inventory[patch.instance_id]
        test_spec = test_specs[patch.instance_id]
        worker_client = docker.from_env()
        try:
            image_id = assert_expected_image(worker_client, patch, inventory_row)
            remove_stale_container(worker_client, test_spec, patch.run_id, image_id)
            prediction = {
                KEY_MODEL: MODEL_NAME,
                KEY_PREDICTION: patch.patch,
                KEY_INSTANCE_ID: patch.instance_id,
            }
            result = run_with_existing_image_only(
                test_spec,
                prediction,
                worker_client,
                patch.run_id,
                image_id,
                timeout,
            )
            report_path, _, _ = get_report_paths(patch)
            return patch, result, report_path
        finally:
            worker_client.close()

    original_builder = swebench_run_evaluation.build_container
    swebench_run_evaluation.build_container = _build_container_from_verified_image
    try:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(evaluate_patch, patch): patch for patch in pending_patches}
            for future in as_completed(futures):
                patch = futures[future]
                try:
                    _, result, report_path = future.result()
                    if not result or not report_path.is_file():
                        _, _, test_output_path = get_report_paths(patch)
                        counts["errors"] += 1
                        print(
                            f"ERROR {patch.run_id}: SWE-bench produced no report; "
                            f"inspect {test_output_path.parent / 'run_instance.log'}"
                        )
                        continue
                    report = existing_report(
                        patch, tests_by_issue[patch.instance_id]
                    )
                    if report is None:
                        raise RuntimeError(
                            "SWE-bench returned a report but none was persisted at "
                            f"{report_path}."
                        )
                    counts["completed"] += 1
                    if report["resolved"]:
                        counts["passed"] += 1
                    else:
                        counts["regression_failed"] += 1
                    print(
                        f"COMPLETED {patch.run_id}: "
                        f"{'passed' if report['resolved'] else 'regression failures'} "
                        f"({len(report_failure_names(report))} failing test(s)); "
                        f"report={report_path}"
                    )
                except (ImageIntegrityError, ContainerCleanupError):
                    raise
                except Exception as exc:
                    counts["errors"] += 1
                    print(
                        f"ERROR {patch.run_id}: {type(exc).__name__}: {exc}\n"
                        f"{traceback.format_exc()}"
                    )
    finally:
        swebench_run_evaluation.build_container = original_builder

    # Reports are the only persistent completion state. Re-read them to count
    # work completed by this invocation and any matching reports from prior runs.
    final = Counter()
    final["skipped_empty"] = sum(not patch.patch.strip() for patch in patches)
    final["errors"] = counts["errors"]
    for patch in patches:
        if not patch.patch.strip():
            continue
        try:
            report = existing_report(patch, tests_by_issue[patch.instance_id])
        except Exception as exc:
            final["errors"] += 1
            print(f"REPORT VALIDATION ERROR {patch.run_id}: {exc}")
            continue
        if report is None:
            final["pending"] += 1
        else:
            if patch.run_id in previously_completed_run_ids:
                final["reused"] += 1
            else:
                final["completed"] += 1
            if report["resolved"]:
                final["passed"] += 1
            else:
                final["regression_failed"] += 1
    return dict(final)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run regression patches for the 147 issue images in the supplied "
            "verified-image inventory. No image build, pull, or removal is allowed."
        )
    )
    parser.add_argument(
        "--repair_dirs",
        nargs=4,
        required=True,
        type=Path,
        help="The four repair directories, in the documented order.",
    )
    parser.add_argument("--regression_tests", required=True, type=Path)
    parser.add_argument(
        "--image_inventory",
        type=Path,
        default=Path("/tmp/swebench_lite_147_image_audit_20biwpmn.csv"),
    )
    parser.add_argument("--timeout", type=int, default=1200)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    inventory = load_image_inventory(args.image_inventory)
    regression_tests = read_regression_tests(args.regression_tests)
    instances, test_specs = build_test_specs(
        inventory, regression_tests, "princeton-nlp/SWE-bench_Lite"
    )
    patches = load_patch_plan(args.repair_dirs, set(inventory))
    client = docker.from_env()
    verify_local_images(inventory, client, instances, test_specs)
    print(
        f"Verified all {len(inventory)} image tags against the saved image IDs "
        "and current Linux architectures."
    )

    summary = run_batch(
        patches,
        inventory,
        regression_tests,
        test_specs,
        client,
        args.timeout,
        args.dry_run,
        args.workers,
    )
    if args.dry_run:
        return 0
    print("\nFinal summary")
    for key in (
        "completed",
        "reused",
        "passed",
        "regression_failed",
        "skipped_empty",
        "errors",
        "pending",
    ):
        print(f"{key}: {summary.get(key, 0)}")
    print(
        "SWE-bench reports: logs/run_evaluation/<run_id>/<model_name_or_path>/"
        "<instance_id>/report.json"
    )
    print("Evaluation images were not built, pulled, or removed.")
    return 0 if summary.get("pending", 0) == 0 and summary.get("errors", 0) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
