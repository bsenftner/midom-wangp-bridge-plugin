# Still-image depth v1: Bridge 0.8.20

2026-12-22. Bilaterally frozen: tests/fixtures/image_depth_estimation_v1_draft2.json
SHA-256 ab0aea6239c3b3d857746d80b076db9a25373bedc2e30c655c96effb6cf6e185.

## What exists

- plugin.py: discovery and candidate gate, retained candidate, claim and source
  binding, authenticated input, progress and cancellation, one numerical
  upload and checked completion. The shared storyboard job label does not
  select FFmpeg. The normal file receipt path is unchanged.
- depth_processing.py: offline checks, local checkpoint fingerprinting,
  oriented opaque RGB preparation, one DA3 Metric Large BF16 inference,
  reciprocal resize and float serialization. No downloads, preferences,
  worker journal, preview upload or retry. The two runtime files belong
  together. Missing prerequisites withhold the depth processor.
- tests/test_depth_processing.py: exercise the gated route with mock HTTP,
  injected reservation and synthetic predictions. No actual GPU inference.
  tests/test_depth_contract_draft.py remains an independent offline oracle.

An accepted numerical receipt does not mean the parent completed. If an
upload or completion response is lost or cannot be validated, the worker
does not report a retryable failure, resubmit or regenerate. Midom owns
authorization, durable acceptance, replay, cancellation and reconciliation.
The worker conservatively stops writes at the original claim expiry; it
does not infer a lease extension from heartbeats.

## Interoperability

Used the local Midom src/app/api/image_depth.py pure helpers offline.
The frozen synthetic bytes passed validate_plane. derive_preview produced
decoded grayscale SHA-256
50c3f81869db39a02c54c5e6db213a1129370acd469574f597b99dc8694a257a.
Both fresh and replay receipt and completion acknowledgements matched.
This does not exercise HTTP routes, storage, access checks or live pairing.

Focused local run: 434 passed, including 12 exclusion checks, 67 adapter checks, 85 contract
checks, and FlashVSR, progress, panel and overlay regressions. Full suite not
completed. Reproduce from the Bridge directory:

```sh
python3 -m pytest -q tests/test_depth_processing.py tests/test_depth_contract_draft.py \
  tests/test_flashvsr_crop_upscale_detail.py tests/test_flashvsr_profile_compatibility.py \
  tests/test_job_progress_coalescing.py tests/test_media_assembly_overlay_runtime.py \
  tests/test_overlay_png_on_video.py tests/test_depth_gpu_exclusion.py tests/test_worker_panel.py
```

## Shared GPU coordination

WanGP's shared/deepy/hybrid.py SharedState.__deepcopy__ deliberately
preserves gen and service across browser tabs. The Generate UI constructs
that state and HybridService in wgp.py. A separate headless API session is
not proof of ownership. The adapter requires the plugin's UI component
and the hybrid service to point to the same gen and service objects.

The adapter uses WanGP's gen_lock and process_status protocol. It refuses
pending, active, paused and resident work. It does not use the native
try_acquire shortcut for a retiring process:main: wgp.py release_gen clears
main_process_running before clearing process_status in a separate lock
section. Nor does it call the unconditional native release on a changed
owner. A final failed CUDA fence leaves the slot unavailable and stops
Bridge polling; inspect the process and restart WanGP before resuming.

tests/test_depth_gpu_exclusion.py uses the checkout's SharedState class
and native process_locks functions with synthetic service state and no
CUDA. Twelve offline cases cover both arrival orders, queue retirement,
busy/ambiguous state, cancellation, owner loss and synchronization errors.
This is not proof of coverage for arbitrary headless clients or other
processes. Recheck these native internals after WanGP updates.

## Release status

The operator reported successful paired testing on the 0.8.19 development
build: preservation of numerical depth, varied photographs, cancellation,
GPU sharing and ordinary generation afterward. The 0.8.20 release removes
the development origin check. Pairing and refresh now use the same
capability report, with local preflight repeated at candidate and claim.
The server independently decides whether to admit a job.

This is not evidence of a Live deployment, universal GPU compatibility,
or measurements at every resource ceiling. Check model-use permissions
and installed checkpoint provenance for the deployment. Monitor peak
memory, color handling, cancellation and recovery when rolling out.
Never infer a committed result from an upload receipt alone.
