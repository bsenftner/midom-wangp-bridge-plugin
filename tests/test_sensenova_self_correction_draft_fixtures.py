"""Joint-review fixtures only: no Pass 2 worker executor or advertisement."""

import ast
import base64
import copy
import hashlib
import io
import json
import os
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from sensenova_self_correction_draft import (
    BASELINE, BASELINE_SHA, CAPABLE_COPY, CONTRACT, DRAFT_REVISION, FIXTURES, MODEL, PREVIEW_LIMIT, PROFILES, READ_LIMIT, SET_ID,
    completion_error, depth, envelope_error, longest, materialize_bytes, nested_object,
    review_fields, select_error, sha, sized_object, wire_bytes,
)


def strict_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def read(name):
    return json.loads((FIXTURES / name).read_text(), object_pairs_hook=strict_object)


DISCOVERY, JOBS, PROGRESS, COMPLETIONS, REVIEWS, REJECTIONS, BOUNDARIES = [
    read(name) for name in ("discovery.json", "jobs.json", "progress.json", "completion.json",
                            "reviews.json", "rejections.json", "boundaries.json")
]


def test_draft_manifest_and_unchanged_pass1_fixture():
    manifest = read("manifest.json")
    assert manifest["draft_revision"] == DRAFT_REVISION == 2
    assert manifest["frozen"] is manifest["runtime_implementation"] is manifest["runtime_advertisement"] is False
    assert sha(BASELINE.read_bytes()) == manifest["baseline_fixture_sha256"] == BASELINE_SHA
    for name, digest in manifest["files"].items():
        assert sha((FIXTURES / name).read_bytes()) == digest
        assert read(name)["fixture_set_id"] == SET_ID
        assert read(name)["draft_revision"] == DRAFT_REVISION
        assert read(name)["status"] == "draft_not_frozen_not_implemented_not_advertised"


def test_complete_discovery_is_bounded_and_additive():
    record = DISCOVERY["model_capability"]["limits"]["self_correction_contracts"][CONTRACT]
    assert record["accelerator_profile_ids"] == PROFILES
    assert record["modes"] == ["automatic", "always_review"]
    assert record["max_outputs"] == record["native_batch_size"] == 1
    assert record["max_revision_renders"] == 3 and record["final_image_only"] is True
    assert record["review_read_max_bytes"] == READ_LIMIT
    assert record["review_preview_max_bytes"] == PREVIEW_LIMIT
    report = DISCOVERY["pairing_report"]
    assert len(wire_bytes(report)) == DISCOVERY["pairing_report_bytes"] <= 262144
    assert depth(report) == DISCOVERY["pairing_report_depth"] <= 10
    assert longest(report) <= 4096
    assert envelope_error(report, None, capabilities=True) is None
    old = next(item for item in report["models"] if item.get("model_id") == "sensenova_u1_5_8b_mot")
    assert old == DISCOVERY["unchanged_u15_capability"]
    assert "self_correction_contracts" not in old["limits"]
    new = copy.deepcopy(DISCOVERY["model_capability"])
    del new["limits"]["self_correction_contracts"]
    for profile, legacy in zip(new["accelerator_profiles"], DISCOVERY["legacy_worker_model_capability"]["accelerator_profiles"]):
        assert CAPABLE_COPY in profile["description"]
        profile["description"] = legacy["description"]
    assert new == DISCOVERY["legacy_worker_model_capability"]
    assert all(CAPABLE_COPY not in profile["description"]
               for profile in DISCOVERY["legacy_worker_model_capability"]["accelerator_profiles"])


def test_off_is_byte_identical_under_the_existing_serialization():
    original = json.loads(BASELINE.read_text())["profiles"][0]
    off = JOBS["off"]
    for kind in ("candidate", "claim"):
        assert wire_bytes(off[kind]) == wire_bytes(original[kind])
        assert sha(wire_bytes(off[kind])) == off[kind + "_wire_sha256"]
    assert "self_correction" not in off["candidate"]["summary"]
    assert "self_correction" not in off["claim"]["generation"]
    assert JOBS["explicit_disabled_api_normalization"]["queued_claim"] == off["claim"]
    assert JOBS["explicit_disabled_api_normalization"]["queued_candidate"] == off["candidate"]
    assert select_error(off["candidate"], off["claim"], DISCOVERY["legacy_worker_model_capability"]) is None
    assert JOBS["off_completion_reference"]["generation_metadata"]["self_correction"] == "Disabled"


@pytest.mark.parametrize("case", JOBS["enabled"], ids=lambda case: case["case_id"])
def test_enabled_candidate_claim_and_native_mapping(case):
    queued, claimed = case["candidate"], case["claim"]
    assert select_error(queued, claimed, DISCOVERY["model_capability"]) is None
    assert queued["summary"]["self_correction"] == claimed["generation"]["self_correction"]
    assert claimed["output"]["count"] == 1 and claimed["output"]["color_mode"] == "rgb"
    native = case["expected_native_settings"]
    mode = claimed["generation"]["self_correction"]["mode"]
    assert native["custom_settings"]["self_correction"] == {"automatic": "Enabled", "always_review": "Always"}[mode]
    assert native["multi_prompts_gen_type"] == "FG"
    assert native["batch_size"] == native["repeat_generation"] == 1
    assert native["_api"] == {"return_side_files": True}
    assert case["native_call_expectations"] == {"max_images": 4, "always_review": mode == "always_review"}
    assert "Keep Draft" not in native["custom_settings"]["self_correction"]


def test_both_modes_cover_all_profiles_and_ordered_reference_shapes():
    combinations = {(case["claim"]["generation"]["accelerator_profile_id"],
                     case["claim"]["generation"]["self_correction"]["mode"]) for case in JOBS["enabled"]}
    assert combinations == {(profile, mode) for profile in PROFILES for mode in ("automatic", "always_review")}
    ordered = next(case for case in JOBS["enabled"] if case["case_id"] == "ordered_references")
    assert [item["sequence"] for item in ordered["claim"]["inputs"]] == [0, 1, 2]
    assert ordered["candidate"]["summary"]["reference_image_count"] == 3
    primary = next(case for case in JOBS["enabled"] if case["case_id"] == "primary_reference")
    assert primary["claim"]["generation"]["reference_mode"] == "first_reference_defines_dimensions"


def test_candidate_claim_scope_is_explicit_and_unrelated_fields_are_not_removed():
    assert JOBS["candidate_claim_example_scope"] == "contract_fields_only_not_full_midom_payloads"
    assert "without removing any existing Midom fields" in JOBS["integration_rule"]
    job = copy.deepcopy(JOBS["enabled"][0])
    job["candidate"]["summary"]["opaque_existing_midom_fields"] = {"preserve": [1, 2, 3]}
    job["claim"]["generation"]["opaque_existing_midom_fields"] = {"preserve": [4, 5, 6]}
    before = copy.deepcopy(job)
    assert select_error(job["candidate"], job["claim"], DISCOVERY["model_capability"]) is None
    assert job == before


@pytest.mark.parametrize("case", COMPLETIONS["cases"], ids=lambda case: case["case_id"])
def test_complete_examples_match_measured_artifacts_and_execution(case):
    assert completion_error(case) is None
    received = case["received_artifact"]
    artifact = next(value for value in COMPLETIONS["artifacts"].values() if value["sha256"] == received["sha256"])
    data = base64.b64decode(artifact["bytes_base64"], validate=True)
    assert len(data) == artifact["bytes"] and sha(data) == received["sha256"]
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        assert image.size == (1280, 720) and image.mode == "RGB"
        assert {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}[image.format] == artifact["mime_type"]
    metadata = case["payload"]["generation_metadata"]["self_correction"]
    assert metadata["text_accuracy"] == "not_verified"
    assert envelope_error(case["payload"]["generation_metadata"], case["payload"]["processing_metadata"]) is None
    if case["case_id"] == "revision_ceiling":
        assert metadata["observed_render_count"] == 4 and metadata["observed_revision_count"] == 3
        assert case["final_image_reviewed_again"] is False
    if case["case_id"] == "unknown_counts":
        assert metadata["observed_render_count"] is metadata["observed_revision_count"] is None


@pytest.mark.parametrize("case", REVIEWS["cases"], ids=lambda case: case["case_id"])
def test_executable_review_byte_vectors(case):
    raw = materialize_bytes(case["byte_recipe"])
    result = review_fields(raw, source=case["source"])
    assert result == case["expected"]
    preview = result["review_preview"]
    if preview is not None:
        assert len(preview.encode("utf-8")) <= PREVIEW_LIMIT
        assert raw.decode("utf-8").startswith(preview)
    if result["review_sha256"] is not None:
        assert result["review_sha256"] == hashlib.sha256(raw).hexdigest()
    if case["case_id"] == "utf8_crossing":
        assert len(preview.encode("utf-8")) == 4095
    if case["case_id"] == "invalid_utf8_after_preview":
        assert result["review_status"] == "invalid_utf8" and result["review_preview"] is None
    if case["case_id"] == "overflow_stream":
        assert result["review_original_bytes"] is result["review_sha256"] is None
    assert case["stream_read_max_bytes"] == (65537 if case["source"] == "associated_file_stream" else 0)


@pytest.mark.parametrize("review", REVIEWS["cases"], ids=lambda case: case["case_id"])
def test_review_quality_does_not_replace_execution_evidence_or_fail_valid_delivery(review):
    case = copy.deepcopy(COMPLETIONS["cases"][0])
    case["payload"]["generation_metadata"]["self_correction"].update(review["expected"])
    assert completion_error(case) is None


def set_path(value, path, replacement):
    keys = path.split(".")
    current = value
    for key in keys[:-1]:
        current = current[int(key)] if isinstance(current, list) else current[key]
    current[int(keys[-1]) if isinstance(current, list) else keys[-1]] = copy.deepcopy(replacement)


@pytest.mark.parametrize("case", REJECTIONS["cases"], ids=lambda case: case["case_id"])
def test_explicit_rejections(case):
    if case["scope"] == "completion":
        completion = copy.deepcopy(next(item for item in COMPLETIONS["cases"] if item["case_id"] == case["base_case_id"]))
        set_path(completion, case["set_path"], case["value"])
        error = completion_error(completion)
    else:
        job = copy.deepcopy(JOBS["off"] if case["base_case_id"] == "off" else next(
            item for item in JOBS["enabled"] if item["case_id"] == case["base_case_id"]))
        cap = copy.deepcopy(DISCOVERY["model_capability"])
        if case["scope"] == "discovery":
            set_path(cap, case["set_path"], case["value"])
        elif case["scope"] == "candidate_only":
            set_path(job["candidate"], case["set_path"], case["value"])
        else:
            set_path(job["claim"], case["set_path"], case["value"])
            if case["scope"] == "candidate_and_claim":
                path = case["set_path"]
                path = "summary." + path[len("generation."):] if path.startswith("generation.") else {
                    "output.count": "summary.output_count"}.get(path, path)
                set_path(job["candidate"], path, case["value"])
        error = select_error(job["candidate"], job["claim"], cap)
    assert error == case["expected_reason"]


def test_matching_outer_and_inner_recipe_still_must_match_stored_recipe():
    case = copy.deepcopy(COMPLETIONS["cases"][0])
    case["payload"]["generation_metadata"]["recipe_version"] = "unrequested_recipe"
    case["payload"]["generation_metadata"]["self_correction"]["recipe_version"] = "unrequested_recipe"
    assert completion_error(case) == "completion_selection_mismatch"


def test_empty_critique_is_available_and_cannot_be_invalid_utf8():
    case = copy.deepcopy(COMPLETIONS["cases"][0])
    case["payload"]["generation_metadata"]["self_correction"].update(review_fields(b""))
    assert completion_error(case) is None
    case["payload"]["generation_metadata"]["self_correction"].update(
        review_status="invalid_utf8", review_preview=None, review_truncated=None)
    assert completion_error(case) == "review_metadata_invalid"


@pytest.mark.parametrize("case", BOUNDARIES["completion_envelopes"], ids=lambda case: case["case_id"])
def test_exact_combined_metadata_size(case):
    generation = sized_object(case["generation_bytes"])
    processing = sized_object(case["processing_bytes"]) if case["processing_bytes"] else {}
    assert envelope_error(generation, processing) == case["expected"]


@pytest.mark.parametrize("case", BOUNDARIES["completion_depths"])
def test_whole_metadata_depth(case):
    value = nested_object(case["depth"])
    assert depth(value) == case["depth"]
    assert envelope_error({}, value) == case["expected"]


@pytest.mark.parametrize("case", BOUNDARIES["completion_strings"])
def test_metadata_string_characters(case):
    assert envelope_error({"value": "x" * case["characters"]}, {}) == case["expected"]


@pytest.mark.parametrize("case", BOUNDARIES["capability_sizes"])
def test_whole_pairing_report_size_boundary(case):
    report = copy.deepcopy(DISCOVERY["pairing_report"])
    overhead = len(wire_bytes({**report, "fixture_padding": {}})) - 2
    report["fixture_padding"] = sized_object(case["bytes"] - overhead, max_string=4096)
    assert len(wire_bytes(report)) == case["bytes"]
    assert envelope_error(report, None, capabilities=True) == case["expected"]


@pytest.mark.parametrize("case", BOUNDARIES["capability_depths"])
def test_pairing_depth_boundary(case):
    report = copy.deepcopy(DISCOVERY["pairing_report"])
    report["fixture_depth"] = nested_object(case["depth"] - 1)
    assert depth(report) == case["depth"]
    assert envelope_error(report, None, capabilities=True) == case["expected"]


@pytest.mark.parametrize("case", BOUNDARIES["preview_envelope_shrink"])
def test_preview_can_shrink_to_fit_the_whole_metadata_budget(case):
    source = next(item for item in REVIEWS["cases"] if item["case_id"] == case["review_case_id"])
    raw = materialize_bytes(source["byte_recipe"])
    generation = copy.deepcopy(COMPLETIONS["cases"][0]["payload"]["generation_metadata"])
    generation["self_correction"].update(review_fields(raw, preview_limit=0))
    processing = sized_object(32768 - len(wire_bytes(generation)) - case["serialized_preview_room_bytes"])
    generation["self_correction"].update(review_fields(raw))
    assert envelope_error(generation, processing) == "too_large"
    for size in range(PREVIEW_LIMIT, -1, -1):
        generation["self_correction"].update(review_fields(raw, preview_limit=size))
        if envelope_error(generation, processing) is None:
            break
    result = generation["self_correction"]
    assert len(result["review_preview"].encode("utf-8")) == case["expected_preview_bytes"]
    assert result["review_truncated"] is True and result["review_sha256"] == sha(raw)
    assert len(wire_bytes(generation)) + len(wire_bytes(processing)) == 32768


def test_progress_is_stage_local_without_a_fictional_schedule():
    events = PROGRESS["events"]
    assert all(event["progress"] == 0 for event in events)
    assert events[4]["current_step"] == 0 and events[1]["current_step"] == 7
    assert events[2]["current_step"] is events[3]["total_steps"] is None
    assert PROGRESS["progress_429"]["inference_action"] == "continue_without_restart"
    assert all("1 of 3" not in event["status"] for event in events)


def test_accelerator_can_disappear_between_candidate_and_claim():
    job = next(item for item in JOBS["enabled"] if item["case_id"] == "always_revision")
    original = copy.deepcopy(DISCOVERY["model_capability"])
    assert select_error(job["candidate"], job["claim"], original) is None
    original["accelerator_profiles"][1]["available"] = False
    assert select_error(job["candidate"], job["claim"], original) == "accelerator_unavailable"


@pytest.mark.parametrize("case", COMPLETIONS["replays"], ids=lambda case: case["case_id"])
def test_identical_completion_replay_and_conflicting_replay_examples(case):
    original = COMPLETIONS["cases"][0]["payload"]
    result = ("idempotent_existing_completion_no_overwrite" if wire_bytes(original) == wire_bytes(case["submitted_payload"])
              else "completion_conflict_no_overwrite")
    assert result == case["expected"]
    # This defines the proposed server decision, not a persistence implementation.


def test_finite_json_is_required_without_swallowing_errors():
    assert envelope_error({"value": float("nan")}, {}) == "nonfinite_or_nonjson"
    assert envelope_error({}, {"value": float("inf")}) == "nonfinite_or_nonjson"


def test_midom_json_measurement_helpers_match_the_draft_convention():
    root = os.environ.get("MIDOM_SOURCE_ROOT")
    if not root:
        pytest.skip("Set MIDOM_SOURCE_ROOT for the optional Midom source cross-check")
    path = Path(root) / "src/app/api/media_workers.py"
    if not path.exists():
        pytest.skip("Local Midom source not present; independent vectors remain executable")
    names = {"_json_size_bytes", "_json_depth", "_json_max_string_length"}
    functions = [node for node in ast.parse(path.read_text()).body if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = {"Any": Any, "json": json}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
    for value in (DISCOVERY["pairing_report"], COMPLETIONS["cases"][0]["payload"]["generation_metadata"], nested_object(8), {"value": "\u5b57\\\""}):
        assert namespace["_json_size_bytes"](value) == len(wire_bytes(value))
        assert namespace["_json_depth"](value) == depth(value)
        assert namespace["_json_max_string_length"](value) == longest(value)
