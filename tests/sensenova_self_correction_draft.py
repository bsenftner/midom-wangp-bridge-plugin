"""Fixture construction and review-only oracles, never imported by the plugin.

This is a proposed contract, not an implementation of worker execution.
Boundary byte recipes are materialized here to keep mirrored JSON compact.
"""

import base64
import copy
import hashlib
import io
import json
import re
import types
from pathlib import Path

from PIL import Image


SET_ID = "sensenova_u16_self_correction_v1_draft_fixtures_v1"
DRAFT_REVISION = 2
CAPABLE_COPY = "Self-correction is off by default. Automatic or Always Review can be selected."
CONTRACT = "sensenova_u16_text_self_correction_v1"
MODEL = "sensenova_u1_6_8b_mot"
RECIPE = "sensenova_u1_6_image_v1"
SELF_FIELDS = {"contract_version", "requested_mode", "effective_native_mode", "recipe_version",
               "accelerator_profile_id", "native_call_completed", "observed_render_count", "observed_revision_count",
               "elapsed_ms", "artifact_index", "artifact_sha256", "text_accuracy", "review_status", "review_preview",
               "review_original_bytes", "review_sha256", "review_truncated"}
PROFILES = ["standard", "sensenova_u1_6_official_8_step", "sensenova_u1_6_official_4_step"]
READ_LIMIT = 65536
PREVIEW_LIMIT = 4096
FIXTURES = Path(__file__).parent / "fixtures/sensenova_u16_self_correction_v1_draft"
BASELINE = Path(__file__).parent / "fixtures/sensenova_u16_pass1_examples.json"
BASELINE_SHA = "ffec2ed261da7df43635a57d68f693e13e13b19d872426d68eda39c8e6ef3715"


def wire_bytes(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def depth(value):
    children = value.values() if isinstance(value, dict) else value if isinstance(value, list) else ()
    return 1 + max((depth(item) for item in children), default=0)


def longest(value):
    if isinstance(value, str):
        return len(value)
    if isinstance(value, dict):
        return max((longest(item) for pair in value.items() for item in pair), default=0)
    if isinstance(value, list):
        return max(map(longest, value), default=0)
    return 0


def envelope_error(generation, processing, *, capabilities=False):
    objects = [generation] if capabilities else [generation, processing]
    try:
        sizes = [len(wire_bytes(value)) for value in objects if value]
    except (ValueError, TypeError):
        return "nonfinite_or_nonjson"
    if sum(sizes) > (262144 if capabilities else 32768):
        return "too_large"
    if any(depth(value) > (10 if capabilities else 8) for value in objects):
        return "too_deep"
    if any(longest(value) > (4096 if capabilities else 8192) for value in objects):
        return "overlong_string"
    return None


def materialize_bytes(recipe):
    if recipe is None:
        return None
    chunks = []
    for part in recipe:
        unit = part["utf8"].encode("utf-8") if "utf8" in part else bytes.fromhex(part["hex"])
        chunks.append(unit * part.get("repeat", 1))
    return b"".join(chunks)


def review_fields(raw, *, source="api_bytes", preview_limit=PREVIEW_LIMIT):
    """A bounded-input policy oracle; this does not read paths or run WanGP."""
    absent = {"review_status": "missing", "review_preview": None, "review_original_bytes": None,
              "review_sha256": None, "review_truncated": None}
    if raw is None:
        return absent
    if len(raw) > READ_LIMIT:
        return {**absent, "review_status": "too_large_to_read",
                "review_original_bytes": len(raw) if source == "api_bytes" else None}
    common = {"review_original_bytes": len(raw), "review_sha256": sha(raw)}
    try:
        raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        return {**absent, **common, "review_status": "invalid_utf8"}
    prefix = raw[:preview_limit].decode("utf-8", errors="ignore")
    return {**common, "review_status": "available", "review_preview": prefix,
            "review_truncated": len(prefix.encode("utf-8")) < len(raw)}


def review_vectors():
    specs = [
        ("native_stock", [{"utf8": "No correction: the review of the draft found nothing to fix."}], "api_bytes"),
        ("empty", [], "api_bytes"),
        ("ascii_4096", [{"utf8": "A", "repeat": 4096}], "api_bytes"),
        ("ascii_4097", [{"utf8": "A", "repeat": 4097}], "api_bytes"),
        ("utf8_crossing", [{"utf8": "Z", "repeat": 4095}, {"utf8": "\u00e9"}], "api_bytes"),
        ("cjk", [{"utf8": "\u5b57", "repeat": 1370}], "api_bytes"),
        ("escaped_json", [{"utf8": "\\", "repeat": 4097}], "api_bytes"),
        ("html_is_plain_text", [{"utf8": "Model review: <script>alert(1)</script>"}], "api_bytes"),
        ("invalid_utf8_after_preview", [{"utf8": "A", "repeat": 4096}, {"hex": "ff"}], "api_bytes"),
        ("read_limit", [{"utf8": "A", "repeat": 65536}], "api_bytes"),
        ("stream_below_limit", [{"utf8": "A", "repeat": 65535}], "associated_file_stream"),
        ("stream_at_limit", [{"utf8": "A", "repeat": 65536}], "associated_file_stream"),
        ("overflow_api", [{"utf8": "A", "repeat": 65537}], "api_bytes"),
        ("overflow_stream", [{"utf8": "A", "repeat": 65537}], "associated_file_stream"),
        ("larger_overflow_stream", [{"utf8": "A", "repeat": 66560}], "associated_file_stream"),
        ("missing", None, "api_bytes"),
    ]
    return [{"case_id": name, "source": source, "byte_recipe": recipe,
             "stream_read_max_bytes": READ_LIMIT + 1 if source == "associated_file_stream" else 0,
             "expected": review_fields(materialize_bytes(recipe), source=source)} for name, recipe, source in specs]


def select_error(candidate, claim, capability):
    """Draft negotiated-selection oracle, intentionally separate from 0.8.15."""
    claim_has_selection = "self_correction" in claim["generation"]
    candidate_has_selection = "self_correction" in candidate["summary"]
    if not claim_has_selection and not candidate_has_selection:
        return None
    if claim_has_selection != candidate_has_selection:
        return "selection_mismatch"
    selected = claim["generation"].get("self_correction")
    summary = candidate["summary"].get("self_correction")
    if selected != summary:
        return "selection_mismatch"
    if not isinstance(selected, dict) or set(selected) != {"contract_version", "mode"}:
        return "selection_invalid"
    if selected["contract_version"] != CONTRACT or selected["mode"] not in ("automatic", "always_review"):
        return "selection_invalid"
    if candidate["model_id"] != MODEL or claim["model_id"] != MODEL:
        return "model_unsupported"
    record = capability.get("limits", {}).get("self_correction_contracts", {}).get(CONTRACT)
    if not record:
        return "contract_unavailable"
    mode = selected["mode"]
    if mode not in record["modes"]:
        return "mode_unavailable"
    generation, brief = claim["generation"], candidate["summary"]
    profile = generation.get("accelerator_profile_id")
    if profile != brief.get("accelerator_profile_id") or profile not in record["accelerator_profile_ids"]:
        return "profile_mismatch"
    if not any(p["profile_id"] == profile and p.get("available") is True for p in capability["accelerator_profiles"]):
        return "accelerator_unavailable"
    if any(key in fields for fields in (generation, brief) for key in ("custom_settings", "native_settings")):
        return "native_settings_forbidden"
    if generation.get("options", {}).get("multi_prompts_gen_type") != "FG" or brief.get("options", {}).get("multi_prompts_gen_type") != "FG":
        return "prompt_mode_invalid"
    if any(type(value) is not int or value != 1 for value in (claim["output"]["count"], brief["output_count"])):
        return "output_count_invalid"
    if any(type(fields.get(key, 1)) is not int or fields.get(key, 1) != 1
           for fields in (generation, brief) for key in ("batch_size", "repeat_generation")):
        return "native_batch_invalid"
    return None


def completion_error(case):
    metadata = case["payload"]["generation_metadata"]["self_correction"]
    if not isinstance(metadata, dict) or set(metadata) != SELF_FIELDS:
        return "completion_schema_invalid"
    evidence = case["execution_evidence"]
    if evidence["cancel_requested"] or evidence["cancelled"]:
        return "cancel_requested"
    if evidence["session_success"] is not True:
        return "native_failure"
    if metadata["native_call_completed"] is not True or evidence["native_correction_returned_final"] is not True:
        return "execution_evidence_missing"
    if not evidence["fresh_job_association"]:
        return "artifact_association_invalid"
    if evidence["native_max_images"] != 4:
        return "native_bound_invalid"
    if evidence["distinct_final_image_count"] != 1:
        return "output_count_invalid"
    if metadata["artifact_sha256"] != case["received_artifact"]["sha256"]:
        return "artifact_hash_mismatch"
    if type(metadata["artifact_index"]) is not int or metadata["artifact_index"] != 0:
        return "artifact_index_invalid"
    artifacts = case["payload"].get("artifacts")
    if not isinstance(artifacts, list) or len(artifacts) != 1:
        return "output_count_invalid"
    if not isinstance(artifacts[0], dict) or any(
        type(artifacts[0].get(key)) is not int or artifacts[0][key] != case["received_artifact"][key]
        for key in ("artifact_id", "file_id", "artifact_index")
    ):
        return "artifact_reference_mismatch"
    outer = case["payload"]["generation_metadata"]
    stored_recipe = case["stored_recipe"]
    if (case["payload"].get("model_id") != MODEL or outer.get("model_id") != MODEL
            or any(outer.get(key) != stored_recipe[key] for key in ("recipe_version", "accelerator_profile_id"))
            or type(outer.get("num_inference_steps")) is not int
            or outer["num_inference_steps"] != stored_recipe["num_inference_steps"]
            or any(type(outer.get(key)) not in (int, float) or outer[key] != stored_recipe[key]
                   for key in ("guidance_scale", "flow_shift"))):
        return "completion_selection_mismatch"
    if (metadata["contract_version"] != CONTRACT or metadata["recipe_version"] != RECIPE
            or metadata["recipe_version"] != stored_recipe["recipe_version"]
            or metadata["accelerator_profile_id"] != case["requested_profile_id"]
            or metadata["accelerator_profile_id"] != stored_recipe["accelerator_profile_id"]
            or metadata["requested_mode"] != case["requested_mode"]
            or metadata["effective_native_mode"] != {"automatic": "Enabled", "always_review": "Always"}.get(case["requested_mode"])):
        return "completion_selection_mismatch"
    renders, revisions = metadata["observed_render_count"], metadata["observed_revision_count"]
    if ((renders is not None and (type(renders) is not int or not 1 <= renders <= 4))
            or (revisions is not None and (type(revisions) is not int or not 0 <= revisions <= 3))
            or (renders is not None and revisions is not None and renders != revisions + 1)):
        return "counts_invalid"
    if type(metadata["elapsed_ms"]) is not int or metadata["elapsed_ms"] < 0:
        return "elapsed_invalid"
    if metadata["text_accuracy"] != "not_verified":
        return "accuracy_claim_invalid"
    review_status = metadata["review_status"]
    preview, length, digest, truncated = [metadata[key] for key in (
        "review_preview", "review_original_bytes", "review_sha256", "review_truncated")]
    if review_status not in ("available", "missing", "invalid_utf8", "too_large_to_read"):
        return "review_metadata_invalid"
    if review_status == "missing":
        if any(value is not None for value in (preview, length, digest, truncated)):
            return "review_metadata_invalid"
    elif review_status == "too_large_to_read":
        if any(value is not None for value in (preview, digest, truncated)) or (
                length is not None and (type(length) is not int or length <= READ_LIMIT)):
            return "review_metadata_invalid"
    else:
        if type(length) is not int or not 0 <= length <= READ_LIMIT or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            return "review_metadata_invalid"
        if review_status == "invalid_utf8":
            if length == 0 or preview is not None or truncated is not None:
                return "review_metadata_invalid"
        else:
            if not isinstance(preview, str) or type(truncated) is not bool:
                return "review_metadata_invalid"
            try:
                preview_bytes = preview.encode("utf-8", errors="strict")
            except UnicodeError:
                return "review_metadata_invalid"
            if len(preview_bytes) > PREVIEW_LIMIT or length < len(preview_bytes) or truncated != (len(preview_bytes) < length):
                return "review_metadata_invalid"
            if not truncated and sha(preview_bytes) != digest:
                return "review_hash_mismatch"
    return envelope_error(case["payload"]["generation_metadata"], case["payload"].get("processing_metadata", {}))


def sized_object(target, *, max_string=8192):
    """Materialize exact compact-UTF8 byte boundaries, without overlong strings."""
    result = {"fixture_padding": []}
    while len(wire_bytes(result)) < target:
        remaining = target - len(wire_bytes(result))
        cost = 2 if not result["fixture_padding"] else 3
        if remaining < cost:
            result["fixture_padding"][-1] += "x" * remaining
            break
        result["fixture_padding"].append("x" * min(max_string - 2, remaining - cost))
    assert len(wire_bytes(result)) == target
    return result


def nested_object(target_depth):
    value = "x"
    for _ in range(target_depth - 1):
        value = {"node": value}
    return value


def build_bundle():
    from test_sensenova_u16 import load_plugin_module, make_bridge
    baseline = json.loads(BASELINE.read_text())
    module = load_plugin_module()
    report = make_bridge(module)._capabilities()
    capability = copy.deepcopy(baseline["capability"])
    record = {"modes": ["automatic", "always_review"], "accelerator_profile_ids": PROFILES,
              "reference_modes": capability["limits"]["reference_modes"],
              "delivery_resolutions": capability["limits"]["resolutions"], "prompt_processing_mode": "FG",
              "max_outputs": 1, "native_batch_size": 1, "max_revision_renders": 3, "final_image_only": True,
              "review_preview_max_bytes": PREVIEW_LIMIT, "review_read_max_bytes": READ_LIMIT,
              "review_stream_probe_extra_bytes": 1}
    capability["limits"]["self_correction_contracts"] = {CONTRACT: record}
    for profile in capability["accelerator_profiles"]:
        prefix = ("SenseNova U1.6 native 50-step Standard recipe; no accelerator."
                  if profile["profile_id"] == "standard" else f"Official SenseNova U1.6 {profile['steps']}-step accelerator.")
        profile["description"] = prefix + " " + CAPABLE_COPY
    for item in report["models"]:
        if item.get("model_id") == MODEL:
            item["limits"]["self_correction_contracts"] = {CONTRACT: copy.deepcopy(record)}
            item["accelerator_profiles"] = copy.deepcopy(capability["accelerator_profiles"])
    common = {"fixture_set_id": SET_ID, "draft_revision": DRAFT_REVISION,
              "status": "draft_not_frozen_not_implemented_not_advertised"}
    discovery = {**common, "contract_version": CONTRACT, "model_capability": capability, "pairing_report": report,
                 "simulation": "Optional processors and Fish discovery are omitted by test stubs; accelerator files are simulated as installed. This is not a captured GPU pairing report.",
                 "pairing_report_bytes": len(wire_bytes(report)), "pairing_report_depth": depth(report),
                 "legacy_worker_model_capability": baseline["capability"],
                 "unchanged_u15_capability": baseline["legacy_u15_capability"]}
    source = baseline["profiles"][0]
    off = {"candidate": source["candidate"], "claim": source["claim"],
           "candidate_wire_sha256": sha(wire_bytes(source["candidate"])),
           "claim_wire_sha256": sha(wire_bytes(source["claim"]))}
    jobs = {**common,
        "candidate_claim_example_scope": "contract_fields_only_not_full_midom_payloads",
        "integration_rule": "Add the enabled self_correction selection without removing any existing Midom fields, including prompt preview, image size and prompt-expansion source. These examples do not redefine the complete Midom serializers.",
        "off": off, "explicit_disabled_api_normalization": {
        "api_selection": {"contract_version": CONTRACT, "mode": "disabled"},
        "queued_candidate": off["candidate"], "queued_claim": off["claim"],
        "normalization_owner": "Midom before queueing; no explicit disabled object on the worker wire"}, "enabled": []}
    specs = [("automatic_zero", 0, "automatic", 1, 0), ("always_zero", 0, "always_review", 1, 0),
             ("always_revision", 1, "always_review", 2, 1), ("revision_ceiling", 0, "always_review", 4, 3),
             ("unknown_counts", 2, "automatic", None, None), ("ordered_references", 1, "always_review", 3, 2),
             ("primary_reference", 2, "automatic", 2, 1), ("automatic_eight", 1, "automatic", 1, 0),
             ("always_four", 2, "always_review", 2, 1)]
    reviews = {**common, "read_max_bytes": READ_LIMIT, "preview_max_bytes": PREVIEW_LIMIT, "cases": review_vectors()}
    artifacts = {}
    for fmt in ("PNG", "JPEG", "WEBP"):
        buffer = io.BytesIO()
        Image.new("RGB", (1280, 720), (20, 60, 90)).save(buffer, format=fmt)
        data = buffer.getvalue()
        artifacts[fmt] = {"bytes_base64": base64.b64encode(data).decode("ascii"), "sha256": sha(data),
                          "bytes": len(data), "width": 1280, "height": 720, "color_mode": "rgb",
                          "mime_type": {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}[fmt]}
    old_plugin = make_bridge(module)
    old_settings = old_plugin._validate_image_job(off["claim"], off["claim"]["job_id"])
    jobs["off_completion_reference"] = {
        "backend": "wangp", "model_id": MODEL,
        "artifacts": [{"artifact_id": 8999, "file_id": 9099, "artifact_index": 0}],
        "generation_metadata": old_plugin._build_generation_metadata(old_settings, types.SimpleNamespace(), ["native_seed42.png"]),
        "processing_metadata": {}}
    completions = {**common, "artifacts": artifacts, "cases": []}
    for index, (name, profile_index, mode, renders, revisions) in enumerate(specs):
        pair = copy.deepcopy(baseline["profiles"][profile_index])
        if name in ("ordered_references", "primary_reference"):
            pair.update(copy.deepcopy(baseline["ordered_reference_edit"]))
            pair["candidate"]["summary"]["accelerator_profile_id"] = PROFILES[profile_index]
            pair["claim"]["generation"]["accelerator_profile_id"] = PROFILES[profile_index]
            if name == "primary_reference":
                pair["claim"]["inputs"] = pair["claim"]["inputs"][:1]
                pair["claim"]["generation"]["reference_mode"] = "first_reference_defines_dimensions"
                pair["candidate"]["summary"].update(reference_mode="first_reference_defines_dimensions", reference_image_count=1)
        job_id = 2601 + index
        for kind in ("candidate", "claim"):
            pair[kind]["job_id"] = job_id
        selection = {"contract_version": CONTRACT, "mode": mode}
        pair["candidate"]["summary"]["self_correction"] = copy.deepcopy(selection)
        pair["claim"]["generation"]["self_correction"] = copy.deepcopy(selection)
        native = copy.deepcopy(baseline["profiles"][profile_index]["expected_native_recipe"])
        native["custom_settings"]["self_correction"] = "Enabled" if mode == "automatic" else "Always"
        native["_api"] = {"return_side_files": True}
        jobs["enabled"].append({"case_id": name, "candidate": pair["candidate"], "claim": pair["claim"], "expected_native_settings": native,
                                "native_call_expectations": {"max_images": 4, "always_review": mode == "always_review"}})
        fmt = ("PNG", "JPEG", "WEBP")[index % 3]
        received = {key: value for key, value in artifacts[fmt].items() if key != "bytes_base64"}
        received.update(artifact_id=9001 + index, file_id=9101 + index, artifact_index=0)
        review = reviews["cases"][0]["expected"]
        if name == "always_zero":
            review = review_fields(b"The visible title and captions match the requested wording.")
        elif name == "revision_ceiling":
            review = review_fields(b"Review of the draft:\nFix the title.\n\nReview of fix 1:\nFix the subtitle.\n\nReview of fix 2:\nAlign the footer.")
        metadata = {"contract_version": CONTRACT, "requested_mode": mode, "effective_native_mode": native["custom_settings"]["self_correction"],
                    "recipe_version": RECIPE, "accelerator_profile_id": PROFILES[profile_index], "native_call_completed": True,
                    "observed_render_count": renders, "observed_revision_count": revisions, "elapsed_ms": 180000,
                    "artifact_index": 0, "artifact_sha256": received["sha256"], "text_accuracy": "not_verified", **review}
        payload = {"backend": "wangp", "model_id": MODEL,
                   "artifacts": [{key: received[key] for key in ("artifact_id", "file_id", "artifact_index")}],
                   "generation_metadata": {"model_id": MODEL, "recipe_version": RECIPE, "accelerator_profile_id": PROFILES[profile_index],
                       "num_inference_steps": native["num_inference_steps"], "guidance_scale": native["guidance_scale"], "flow_shift": 3.0,
                       "prompt_processing_mode": "FG", "reference_mode": pair["claim"]["generation"]["reference_mode"],
                       "requested_resolution": "1280x720", "internal_render_resolution": "5440x3072", "final_output_resolution": "1280x720",
                       "ordered_reference_inputs": [{"input_id": item["input_id"], "sequence": item["sequence"], "role": item["role"],
                                                      "sha256": sha(f"synthetic-reference-{item['input_id']}".encode())} for item in pair["claim"]["inputs"]],
                       "self_correction": metadata}, "processing_metadata": {}}
        completions["cases"].append({"case_id": name, "job_id": job_id, "requested_mode": mode,
            "requested_profile_id": PROFILES[profile_index], "payload": payload, "received_artifact": received,
            "stored_recipe": {"recipe_version": RECIPE, "accelerator_profile_id": PROFILES[profile_index],
                              "num_inference_steps": native["num_inference_steps"],
                              "guidance_scale": native["guidance_scale"], "flow_shift": native["flow_shift"]},
            "execution_evidence": {"session_success": True, "cancel_requested": False, "cancelled": False,
                "native_correction_returned_final": True, "fresh_job_association": True,
                "native_max_images": 4, "distinct_final_image_count": 1},
            "native_observation_note": "Counts come from a scoped native return observer, never from this stock review text or the one uploaded image.",
            "final_image_reviewed_again": False if name == "revision_ceiling" else None})
    replay = copy.deepcopy(completions["cases"][0]["payload"])
    changed = copy.deepcopy(replay)
    changed["generation_metadata"]["self_correction"].update(review_fields(b"A different later review."))
    completions["replays"] = [
        {"case_id": "identical_completion", "original_case_id": "automatic_zero", "submitted_payload": replay,
         "expected": "idempotent_existing_completion_no_overwrite"},
        {"case_id": "changed_review_completion", "original_case_id": "automatic_zero", "submitted_payload": changed,
         "expected": "completion_conflict_no_overwrite"}]
    events = []
    for phase, status, step, total in [
        ("drawing_draft", "Drawing Draft", 0, 8), ("drawing_draft", "Drawing Draft", 7, 8),
        ("reviewing_draft", "Reviewing Draft", None, None), ("writing_critique", "Writing Critique", None, None),
        ("drawing_revision", "Drawing Revision", 0, 8), ("drawing_revision", "Drawing Revision", 7, 8),
        ("reviewing_revision", "Reviewing Revision", None, None)]:
        events.append({"phase": phase, "status": status, "progress": 0, "current_step": step, "total_steps": total})
    progress = {**common, "job_case_id": "always_revision", "job_id": 2603,
                "percentage_semantics": "0 is an existing-wire placeholder, not an overall estimate; enabled-job UI is indeterminate until completion",
                "events": events, "progress_429": {"retry_after_seconds": 4, "action": "coalesce_and_resume_progress_after_deadline", "inference_action": "continue_without_restart"},
                "lease_and_cancellation": "Remain enforced independently of deferred progress posts"}
    rejected = []
    def rejection(name, scope, path, value, reason):
        rejected.append({"case_id": name, "scope": scope, "base_case_id": "always_revision", "set_path": path, "value": value, "expected_reason": reason})
    for name, path, value, reason in [
        ("unknown_mode", "generation.self_correction.mode", "keep_draft", "selection_invalid"),
        ("unknown_version", "generation.self_correction.contract_version", "future", "selection_invalid"),
        ("explicit_disabled_on_wire", "generation.self_correction.mode", "disabled", "selection_invalid"),
        ("unknown_selection_key", "generation.self_correction.extra", True, "selection_invalid"),
        ("explicit_null_both", "generation.self_correction", None, "selection_invalid"),
        ("native_settings", "generation.custom_settings", {"self_correction": "Always"}, "native_settings_forbidden"),
        ("paragraph_mode", "generation.options.multi_prompts_gen_type", "PG", "prompt_mode_invalid"),
        ("extra_outputs", "output.count", 2, "output_count_invalid"),
        ("native_batch", "generation.batch_size", 2, "native_batch_invalid"),
        ("native_batch_boolean", "generation.batch_size", True, "native_batch_invalid"),
        ("native_repeat_boolean", "generation.repeat_generation", True, "native_batch_invalid"),
        ("native_batch_float", "generation.batch_size", 1.0, "native_batch_invalid"),
        ("native_repeat_float", "generation.repeat_generation", 1.0, "native_batch_invalid"),
        ("u15_enabled", "model_id", "sensenova_u1_5_8b_mot", "model_unsupported")]:
        rejection(name, "candidate_and_claim", path, value, reason)
    rejection("summary_claim_disagree", "claim_only", "generation.self_correction.mode", "automatic", "selection_mismatch")
    rejection("null_candidate_with_omitted_claim", "candidate_only", "summary.self_correction", None, "selection_mismatch")
    rejected[-1]["base_case_id"] = "off"
    rejection("null_claim_with_omitted_candidate", "claim_only", "generation.self_correction", None, "selection_mismatch")
    rejected[-1]["base_case_id"] = "off"
    rejection("candidate_batch_boolean", "candidate_only", "summary.batch_size", True, "native_batch_invalid")
    rejection("legacy_worker", "discovery", "limits.self_correction_contracts", {}, "contract_unavailable")
    rejection("accelerator_disappeared_before_claim", "discovery", "accelerator_profiles.1.available", False, "accelerator_unavailable")
    for name, path, value, reason in [
        ("cancel_after_draft", "execution_evidence.cancel_requested", True, "cancel_requested"),
        ("native_failure_after_draft", "execution_evidence.session_success", False, "native_failure"),
        ("no_return_observation", "payload.generation_metadata.self_correction.native_call_completed", False, "execution_evidence_missing"),
        ("saved_draft_not_final", "execution_evidence.native_correction_returned_final", False, "execution_evidence_missing"),
        ("stale_or_wrong_job_output", "execution_evidence.fresh_job_association", False, "artifact_association_invalid"),
        ("native_bound_changed", "execution_evidence.native_max_images", 5, "native_bound_invalid"),
        ("extra_final_image", "execution_evidence.distinct_final_image_count", 2, "output_count_invalid"),
        ("hash_mismatch", "payload.generation_metadata.self_correction.artifact_sha256", "0" * 64, "artifact_hash_mismatch"),
        ("completion_file_id_changed", "payload.artifacts.0.file_id", 999999, "artifact_reference_mismatch"),
        ("completion_artifact_id_changed", "payload.artifacts.0.artifact_id", 999999, "artifact_reference_mismatch"),
        ("outer_recipe_changed", "payload.generation_metadata.recipe_version", "unrequested_recipe", "completion_selection_mismatch"),
        ("outer_steps_changed", "payload.generation_metadata.num_inference_steps", 40, "completion_selection_mismatch"),
        ("outer_guidance_changed", "payload.generation_metadata.guidance_scale", 4.0, "completion_selection_mismatch"),
        ("outer_shift_changed", "payload.generation_metadata.flow_shift", 4.0, "completion_selection_mismatch"),
        ("fabricated_revision_count", "payload.generation_metadata.self_correction.observed_revision_count", 3, "counts_invalid"),
        ("count_over_bound", "payload.generation_metadata.self_correction.observed_render_count", 5, "counts_invalid"),
        ("bool_is_not_count", "payload.generation_metadata.self_correction.observed_render_count", True, "counts_invalid"),
        ("accuracy_verified", "payload.generation_metadata.self_correction.text_accuracy", "verified", "accuracy_claim_invalid"),
        ("completion_mode_changed", "payload.generation_metadata.self_correction.requested_mode", "automatic", "completion_selection_mismatch")]:
        rejection(name, "completion", path, value, reason)
    invalid_empty = copy.deepcopy(next(case for case in completions["cases"] if case["case_id"] == "always_revision")["payload"]["generation_metadata"]["self_correction"])
    invalid_empty.update(review_status="invalid_utf8", review_preview=None, review_original_bytes=0,
                         review_sha256=sha(b""), review_truncated=None)
    rejection("empty_critique_cannot_be_invalid_utf8", "completion", "payload.generation_metadata.self_correction",
              invalid_empty, "review_metadata_invalid")
    for name, path, value, reason in [
        ("unknown_completion_field", "payload.generation_metadata.self_correction.extra", 1, "completion_schema_invalid"),
        ("review_hash_mismatch", "payload.generation_metadata.self_correction.review_sha256", "0" * 64, "review_hash_mismatch"),
        ("preview_too_large", "payload.generation_metadata.self_correction.review_preview", "X" * 4097, "review_metadata_invalid"),
        ("unknown_review_status", "payload.generation_metadata.self_correction.review_status", "verified", "review_metadata_invalid")]:
        rejection(name, "completion", path, value, reason)
    rejection_doc = {**common, "cases": rejected, "failure_rule": "No native-error/cancelled draft delivery, fallback, rerender, lease bypass or replacement parent. Metadata validation errors do not authorize new inference."}
    boundaries = {**common, "completion_envelopes": [
        {"case_id": "combined_exact", "generation_bytes": 16000, "processing_bytes": 16768, "expected": None},
        {"case_id": "combined_over", "generation_bytes": 16000, "processing_bytes": 16769, "expected": "too_large"},
        {"case_id": "generation_exact", "generation_bytes": 32768, "processing_bytes": 0, "expected": None},
        {"case_id": "generation_over", "generation_bytes": 32769, "processing_bytes": 0, "expected": "too_large"}],
        "completion_depths": [{"depth": 8, "expected": None}, {"depth": 9, "expected": "too_deep"}],
        "completion_strings": [{"characters": 8192, "expected": None}, {"characters": 8193, "expected": "overlong_string"}],
        "capability_sizes": [{"bytes": 262144, "expected": None}, {"bytes": 262145, "expected": "too_large"}],
        "capability_depths": [{"depth": 10, "expected": None}, {"depth": 11, "expected": "too_deep"}],
        "preview_envelope_shrink": [{"review_case_id": "ascii_4097", "serialized_preview_room_bytes": 2048, "expected_preview_bytes": 2048},
                                    {"review_case_id": "escaped_json", "serialized_preview_room_bytes": 2048, "expected_preview_bytes": 1024}],
        "scope": "Envelope-only recipes materialize exact payloads. They do not claim fixture_padding is a persisted application field."}
    files = {"discovery.json": discovery, "jobs.json": jobs, "progress.json": progress,
             "completion.json": completions, "reviews.json": reviews, "rejections.json": rejection_doc, "boundaries.json": boundaries}
    serialized = {name: json.dumps(value, indent=2, ensure_ascii=True, allow_nan=False) + "\n" for name, value in files.items()}
    manifest = {**common, "runtime_implementation": False, "runtime_advertisement": False,
                "frozen": False, "baseline_fixture_sha256": BASELINE_SHA,
                "files": {name: sha(data.encode("utf-8")) for name, data in serialized.items()}}
    serialized["manifest.json"] = json.dumps(manifest, indent=2) + "\n"
    return serialized


if __name__ == "__main__":
    print(json.dumps(build_bundle()))
