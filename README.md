# Midom Remote Worker

Midom Remote Worker connects a local WanGP installation to Midom as a project-scoped media worker. The plugin folder/repository slug is `Midom-at-AWS-worker-bridge`.

WanGP provides local access to many open-source image, audio, music, and video models. Midom provides project organization, worker pairing, job queueing, file storage, provenance, and media-production workflows. This plugin is the bridge between them: it lets a local workstation running WanGP claim Midom media jobs, run selected WanGP models or deterministic FFmpeg processing operations, and upload the completed artifacts back to the correct Midom project.

The plugin intentionally exposes a curated model set instead of raw WanGP controls. Normal Midom users should not need to know WanGP prompt-type letters, local LoRA filenames, filesystem paths, sampler internals, or experimental model switches.

## Intended Use And Compatibility

This plugin is supported only as a paired Midom worker. It is deliberately designed for Midom's project-scoped pairing, durable job queue, capability reporting, contract validation, artifact upload, provenance, and authorization flows.

Although it may be technically possible to inspect its behavior or construct requests around it from another application, the plugin is **not** a standalone WanGP API, headless media-generation service, or supported backend for third-party user interfaces. Direct integrations are unsupported and expected to be unstable.

Midom, this Bridge plugin, its job and capability contracts, and WanGP itself evolve quickly. The Bridge is developed against current Midom workflows and the current WanGP release; implementation details, schemas, curated recipes, local settings mappings, and supported operations may change without preserving compatibility for external callers. Do not build production software that depends on direct Bridge invocation. Use Midom as the supported product interface and keep Midom, WanGP, and the plugin current as a coordinated installation.

## Release 0.8.20

Adds **Estimate Depth** for a single existing Project image through Media
Assembly. This replaces the development-only 0.8.19 build. Eligible workers
report the same capability for every pairing. Midom still controls access
and must enable the operation on the server.

- Requires WanGP's shared UI generation state, CUDA BF16 and the pinned
  Depth Anything V3 Metric Large BF16 file at
  `depth/depth_anything_v3_metric_large_bf16.safetensors` within the
  checkpoint search path. No automatic download, model substitution or
  changes to the selected WanGP depth preprocessor.
- Accepts opaque still PNG, JPEG or WebP images up to 16 MiB, 4,194,304
  pixels, 256-4096 pixels per side and 3:1 aspect ratio, subject to any
  lower negotiated limits. EXIF orientation is applied once.
- Uploads one private float32 depth plane. Midom derives the grayscale PNG.
  Smaller values indicate nearer surfaces. Predictions are not calibrated
  distances in meters.
- The workstation operator verified numerical data preservation, varied
  photographs, cancellation, GPU sharing and subsequent ordinary generation
  on the development build. This is not a Live deployment result.

For an existing 0.8.18 or 0.8.19 installation, copy `plugin.py`,
`plugin_info.json` and `depth_processing.py` together. Retain
`overlay_processing.py` and your worker configuration. Restart WanGP,
confirm **0.8.20**, then refresh capabilities for existing pairings.
See the [implementation and verification notes](docs/depth-image-estimation-gated-implementation.md).

## Release 0.8.18

- Fixes Qwen Image 2.1 primary-reference edits and curated variations where a
  landscape reference could override an explicitly requested portrait canvas
  (and vice versa). The whole primary reference is fitted proportionally and
  padded on the declared aligned canvas before native preprocessing; it is not
  stretched, cropped, or used to silently select a different reference mode.
- Preserves original input bytes/hash provenance, supporting-reference order,
  Standard recipes, native alpha and strict delivery validation. No global
  canvas preference, contract, retry or duplicate-submission behavior changes.
- Blake deployed 0.8.18 on the GPU workstation and reported that the affected
  landscape-reference-to-portrait workflow worked well, including image quality.
  This is operator-reported confirmation of that workflow, not separate GPU
  qualification of every route, orientation or model.
- Compatibility checks against WanGP **21.00** (upstream `58031cd9`, MMGP 5.0.0)
  pass **2,135 tests, six skipped**. Coverage includes 33 new native-sizing
  cases. Four native ACE tokenizer CPU vectors also pass. Inference and HTTP
  are mocked; native reference preprocessing and Pillow artifact validation
  are real. The skips cover four Windows-specific and two opt-in browser cases.
- WanGP 21.00 needed a SenseNova test-harness adjustment, not another Bridge
  runtime change. Its split SenseNova U1.6 transformer/text-encoder files and
  H3 INT8 VAE changes remain managed by WanGP. Actual GPU loading and rendering
  after that upstream update are not established for every supported model.

For an existing installation, copy `plugin.py` and `plugin_info.json` together;
retain `overlay_processing.py` and pairing configuration, restart WanGP and
confirm **0.8.18**. No WanGP core patch, new runtime file or Midom contract
change is required for the Qwen fix. See the
[native-sizing regressions](tests/test_qwen21_reference_canvas.py).

## Release 0.8.17

- Fixes the SenseNova U1.6 self-correction preflight rejection reported for
  job 1892. WanGP normalizes custom controls to the model's declared settings,
  removing the legacy `sensenova_kv_cache` key. The Bridge now permits that
  specific omission instead of rejecting an otherwise unchanged recipe.
- Still rejects changed correction modes, retained non-Disabled cache values,
  extra custom controls, batch/step changes and geometry/guidance/shift changes.
  Mismatch diagnostics identify fields and bounded expected/actual values
  without logging prompts or unrelated custom-control values.
- Regression execution now includes WanGP's actual custom-control normalizer
  before the native factory, upload and completion. Frozen contracts, profiles,
  discovery shapes, Off behavior and U1.5 recipes are unchanged.
- Public-checkout verification against WanGP 20.30: **2,101 passed, six skipped**
  in 307.18 seconds, plus four native ACE tokenizer CPU vectors. Earlier focused
  suites: 319 passed. These automated checks use mocked
  inference and HTTP, with real native normalization, native factory Python
  code and Pillow artifact encoding. Separate workstation results follow.

### SenseNova Workstation Results And Guidance

On 2026-11-30, Blake reported successful paired Midom/GPU-workstation tests of
U1.6 fresh infographic generation with Standard + Automatic, and both official
8-step and 4-step profiles with Automatic and Always Review. These are
operator-reported results for the tested prompts and workstation, not a
universal quality or hardware benchmark.

- Fresh text-rich generation was strong. Blake found the tested 8-step result
  flawless. A 4-step Automatic result had one slightly blurred character edge;
  the subsequent 4-step Always Review result looked excellent throughout,
  including Chinese characters. Favor 8-step for final text-rich graphics;
  4-step remains useful when speed matters. Neither guarantees perfect text.
- Job 1895 provides logged evidence of 8-step + Always Review execution:
  two renders, one revision, about 119 seconds of native execution, and accepted
  artifact upload and completion. Critique writing dominated that run, so fewer
  drawing steps do not imply a proportional reduction in total time.
- For reference editing, Blake currently prefers **U1.5**. A U1.6 accelerated
  edit intended to repair one character instead duplicated text and damaged
  the layout; a Standard + Always Review edit was less damaged but still worse
  than fresh generation. This is a practical preference based on his results,
  not a controlled U1.5/U1.6 benchmark or proof that accelerators cannot edit.
- The edit used the downscaled delivery image, not the original high-resolution
  WanGP render. Lost detail may contribute, but does not establish the cause of
  the duplicated content. No native-resolution reference comparison has been
  completed. Reference edits can regenerate unrelated areas; neither the prompt
  nor self-correction guarantees preservation or verified proofreading.

Remaining verification gaps include multiple-reference ordering with correction,
deliberate workstation cancellation/diagnostic fault tests, and broader audio/
video smoke tests after the upstream WanGP update. Earlier records also lack
confirmed joint workstation tests for the additive PNG-on-image/positioned-video
overlays and FlashVSR Crop & Upscale Restore Detail. These are gaps in recorded
end-to-end coverage, not known failures or claims that every plugin feature
has been GPU-tested. Existing automated coverage remains separate.

Both SenseNova versions and the user's exact selections remain available; this
guidance introduces no automatic substitution, profile restriction or contract
change. Midom subsequently adjusted its correction upload validation, and the
new jobs completed successfully; failed historical jobs were not recovered.

Copy `plugin.py` and `plugin_info.json` together, retain `overlay_processing.py`
and pairing configuration, restart WanGP and confirm **0.8.17**. Refresh
capabilities and retry the failed request as a new job. Midom needs no contract
change. The [correction runtime regressions](tests/test_sensenova_self_correction_runtime.py)
cover the native-settings fix and execution/delivery guards.

## Release 0.8.16

- Adds opt-in SenseNova U1.6 text self-correction using the frozen
  `sensenova_u16_text_self_correction_v1` contract. Self-correction is off by
  default. Automatic or Always Review can be selected with matching Midom
  support. U1.5 and existing Off jobs retain their behavior.
- Supports Standard and the exact official U1.6 8-step/4-step profiles, one
  multiline FG brief, one batch item and one final RGB image. Native review
  can add at most three revision renders; it may also retain the first image.
  No model/profile substitution, automatic retry or saved-draft fallback.
- Observes the job-scoped native correction call and final API artifact rather
  than inferring execution or revision counts from filenames or review prose.
  Cancellation and native failures cannot complete by delivering a draft.
- Returns a shallow, hash-linked correction record and at most 4,096 UTF-8
  bytes of Model review text. Critiques over 65,536 bytes are not read/hashed;
  missing or unusable critique text is nonfatal with valid execution evidence.
  Preview text is reduced as necessary for the combined 32-KiB metadata budget.
- Reports drawing/review/critique stages as indeterminate progress while
  preserving throttling, progress-only 429 handling, cancellation and leases.
  Review is not proof of correct text; the fourth final image is not reviewed
  again. Regression checks do not establish GPU quality or joint deployment.
- Final local verification against WanGP 20.20: **2,085 passed, six skipped**,
  plus four native ACE tokenizer CPU vectors. Focused correction/Pass 1 suites:
  303 passed. Model inference and HTTP are mocked; artifact encoding is real.

Copy `plugin.py` and `plugin_info.json` together, retain `overlay_processing.py`
and pairing configuration, restart WanGP and refresh worker capabilities.
For that historical release, the panel shows **0.8.16**. The
[reviewed revision-2 manifest](tests/fixtures/sensenova_u16_self_correction_v1_draft/manifest.json)
identifies the frozen contract fixtures. Historical draft filenames and flags
are retained byte-for-byte; they do not describe current implementation status.

## Release 0.8.15

- Adds **SenseNova U1.6 8B MoT** (`sensenova_u1_6_8b_mot`) alongside U1.5.
  Standard starts at the native 50 steps, guidance 4.0, flow shift 3.0.
  Separate official U1.6 8-step and 4-step profiles use guidance 1.0 and
  flow shift 3.0, with the exact versioned LoRAs from WanGP's shared
  SenseNova directory. Missing accelerators are unavailable, never substituted.
- Preserves U1.5 jobs and its existing 12-step Fast recipe, all three
  reference modes, the three-reference limit and four delivery sizes.
- Explicitly uses FG so one multiline brief remains one infographic. Forces
  self-correction Disabled for this job without changing workstation preferences;
  requests enabling correction are rejected. Reference edits asking to fix
  lettering remain supported ordinary generative edits, not verified proofreading.
- Preserves actual PNG/JPEG/WebP encoding and honest upload naming/MIME, with
  exact delivery dimensions. Canonical output-path aliases are deduplicated;
  genuinely extra U1.6 outputs fail rather than being silently discarded.
- Requires matching Midom selection/serialization support. Self-correction
  is not advertised in this release. Regression checks are not GPU qualification.
- Local verification against WanGP 20.20: **1,866 passed, six skipped**, plus
  four native ACE tokenizer CPU vectors. This includes 84 new U1.6 regressions;
  inference and HTTP are mocked, while image delivery uses real Pillow encoding.

Copy `plugin.py` and `plugin_info.json` together, retain `overlay_processing.py`
and pairing configuration, restart WanGP and refresh worker capabilities.
For that historical release, the panel shows **0.8.15**. First test a single multiline infographic,
then an ordered-reference edit. No historical jobs need to be rewritten.

## Release 0.8.14

- Fixes ACE XL's native-text integrity check for WanGP's template preprocessing
  of lyrics. Ordinary blank section separators and line indentation no longer
  cause `ACE XL native text changed before execution` solely because WanGP
  removes those separators or trims line edges before FG parsing.
- Uses the selected model's actual template/empty-line flags and native parser;
  unexpected word changes or description substitutions still fail. Original
  and effective text hashes remain distinct, and token/safety checks are unchanged.
- Rejects native template macro lines explicitly, rather than letting them
  silently consume lyrics. Genuine mismatches report field names, hashes and
  byte counts without logging lyric or description text.
- The `music_song_v1` contract, recipe, safety profile and capability payload
  are unchanged. No Midom request or capability-normalizer change is required.
- Public-checkout verification: **1,782 passed, six skipped**, plus four
  pinned native-tokenizer CPU vectors. Ten added regressions cover native
  template formatting, meaningful text changes and safe mismatch diagnostics.
  The operator subsequently confirmed that the corrected plugin resolved the
  reported Staging failure; this is not a broader GPU quality benchmark.

Copy `plugin.py` and `plugin_info.json` together, preserve the pairing
configuration and existing `overlay_processing.py`, restart WanGP and refresh
capabilities. The panel should show **0.8.14**. Retry the same lyrics as a new
authorized Midom job; failed historical jobs are not rewritten or rerun.

## Release 0.8.13

- Adds `ace_step_v1_5_xl_music` under the explicit `music_song_v1` contract:
  plain ACE-Step 1.5 XL Turbo, eight steps, no planner, supplied lyrics or
  explicitly selected instrumental mode, and a separate music description.
- Delivers one genuine 48-kHz stereo MP3. Requests allow 5-360 seconds;
  independent delivery safeguards are 362 decoded seconds and 80 MiB.
  Duration differences are not failures or warnings, and lyric coverage is
  not verified. Every take needs human review.
- Counts fully assembled prompts with the loaded native tokenizer before
  encoding; oversized text fails instead of being silently truncated.
  Preserves native MP3 bytes or directly encodes the matching request-scoped
  audio array, without changing global WanGP output settings.
- Keeps existing ACE instrumental, Stable Audio and Fish behavior unchanged.
  No reference audio, covers, voice cloning, automatic retries or substitutions
  are added. Matching Midom integration is required. Local CPU/regression
  checks are not end-to-end GPU qualification.
- Public-checkout verification against WanGP 20.00: **1,772 tests passed,
  six skipped** in 180.41 seconds in the network-restricted test environment,
  plus four pinned native-tokenizer CPU boundary vectors. The new inspector
  also accepted the two retained XL test MP3 recordings without modifying
  their bytes. These are not new paired-worker GPU generation tests.

Copy `plugin.py` and `plugin_info.json` together, keep the existing
`overlay_processing.py`, preserve `worker_config.json`, restart WanGP and
click **Refresh Midom Capabilities**. The panel should show **0.8.13**.

## Release 0.8.12

- Adds the narrow MiniMax H3 FL2VA HyperFlow Flash 14B soundtrack-guided route:
  one start image, required supplied 5-15-second audio, optional ending image,
  six steps, and one exact-size 720p landscape/portrait H.264/AAC MP4. The
  contract is `h3_fl2va_soundtrack_v1`, speed profile `hyperflow_6_step`, duration
  mode `fit_to_driving_audio_max_15`. The supplied soundtrack is used in final
  delivery; no control video, general references or generated-audio fallback
  is exposed. Matching Midom integration is required; lip sync and identity
  still require GPU testing and human take review.
- Adds positioned PNG overlays on images and videos while retaining the old
  full-frame video overlay contract. Install `overlay_processing.py` alongside
  `plugin.py`. Execution is bounded and stateless: no SQLite journal, worker
  receipt store, automatic retry or invented reconciliation endpoint. Midom
  remains responsible for durable workflow reliability and recovery decisions.
- Updates the worker panel with the loaded version, an explicit status summary,
  collapsible pairing setup and clearer action labels. Pairing scope and
  authorization behavior are unchanged.
- Fixes SeedVC discovery for WanGP's current audio-processor import path and
  explicit `v1.0 Speech` configuration. Singing and v2 Speech are not substituted.
- Adds user guides for selecting the 16 supported image models and nine audio
  entries, including their Midom-specific strengths, limits and workflow roles.
- Compatibility testing targets WanGP 20.00 (`f4cfc125`). Automated tests include
  native-source validation and actual FFmpeg processing with mocked inference;
  they do not establish joint GPU behavior or production readiness for H3.
- Public-checkout verification: **1,642 passed, six skipped** in 436.07 seconds
  with `WAN2GP_ROOT` pointing to WanGP 20.00. Four Windows-only and two opt-in
  browser cases were skipped on this Linux run.

Preserve `worker_config.json`, replace the release's runtime files together,
restart WanGP, and click **Refresh Midom Capabilities**. The panel should report
version **0.8.12**. Coordinate new feature support with the current Midom server;
this plugin is not a standalone media service.

## Release 0.8.11

- Ordinary generated-image uploads now derive MIME and the upload filename suffix from decoded PNG/JPEG/WebP bytes. Misleading supported filenames are corrected without re-encoding when no delivery normalization is needed; hashes and original files remain unchanged. Generic claims keep their existing accepted-format behavior, while explicit PNG/RGBA and typed-output requirements remain enforced. Midom's corresponding storage-side filename correction must also be deployed; historical files are not rewritten.
- WanGP 18.80 compatibility: FlashVSR+ Turbo now submits the explicit native `flashvsrplus*2` method; v1.1 retains `flashvsr*2`. Older WanGP 18.21 uses its configuration-selected method through the same isolated handler. Candidate/claim profile IDs and the Midom contract are unchanged. Download manifests, routing, and provenance follow the selected native method; loaded-model/precision checks remain enforced.
- WanGP 18.21 compatibility: Fish Audio now reports the executing decoder's CUDA graphs, Triton, and FlashAttention 2 feature flags and bounded unavailability reasons. Historical engine fields remain available on older runtimes. Speech recipes, contracts, acceptance policies, and speaker routing are unchanged.
- Crop & Upscale Restore Detail now explicitly selects FlashVSR v1.1/BF16 for `flashvsr_x2_standard_v1`, preserving the configured decoder. It no longer inherits WanGP's new FlashVSR+ default.
- Adds `flashvsr_plus_turbo_x2_standard_v1` as a separate Restore Detail profile: FlashVSR+ Turbo/BF16, Full Wan VAE decoder, native Auto Top-K, and three cache windows. Both profiles use one native x2 pass and Lanczos return to the same output canvas.
- FlashVSR jobs use an isolated handler/configuration, with job/client/thread-scoped routing and loaded-model checks. They do not change or save the operator's global FlashVSR settings. Refresh worker capabilities after restarting WanGP; Midom must offer the new profile explicitly rather than silently switch existing jobs.
- GPU quality/performance comparison and end-to-end workstation verification of these changes remain outstanding; automated compatibility tests do not establish restoration quality or speed.
- Latest local verification against WanGP 18.80 (`c4d3efce`): 1,248 tests passed, four Windows-only tests skipped on Linux, including 40 new image-upload encoding cases. The FlashVSR correction also passed all 34 compatibility tests against archived WanGP 18.21 native sources. Native-source tests stub model inference; these are not GPU qualification results.

After installing 0.8.11, preserve the workstation's `worker_config.json`, restart
WanGP, click **Refresh Midom Capabilities**, and reload Midom's Project page. Coordinate
deployment of Midom's storage-side image naming fix: this plugin cannot prevent
an older server from replacing a correct upload name with a misleading target
suffix. No new Midom claim fields or changed profile IDs are required for the
18.80 compatibility correction.

## Release 0.8.10

- Adds Fish Audio Drama 3 Default/FP8 Experts and INT4 Experts: new voices, one-reference cloning, and dialogue with up to three cloned references and 16 scripted speaker labels. Exact reference transcripts are required; the Bridge does not transcribe references or rewrite approved scripts.
- Adds versioned reviewable-audio acceptance alongside unchanged historical v1 behavior. V2 permits 1-120-second generation ceilings with independent 180-second artifact safety; v3 permits 1-180-second generation ceilings with independent 240-second artifact safety. The default generation ceiling remains 60 seconds, and all versions retain the 50 MiB artifact limit.
- Valid v2/v3 takes can complete with review warnings for silence, length, uncertain termination, or over-budget duration. Duration ceilings are not targets. No silent trimming, stretching, replacement, regeneration, or editorial approval occurs. Cancellation, execution failures, unusable media, and safety/integrity failures remain errors.
- Coalesces progress callbacks, status changes, processing stages, and keepalives into at most one progress POST every two seconds per worker. Progress-only HTTP 429 responses honor bounded `Retry-After` backoff without restarting inference. Authorization, leases, artifact uploads, and terminal reports remain enforced separately.
- Fixes duplicate audio-output collection when WanGP reports relative/absolute aliases of the same recording. Paths resolve against the session root with native case rules and filesystem identity checks; genuinely distinct outputs and extra Fish artifact records still fail.
- Keeps completion diagnostics shallow and bounded, validates delivered Fish WAV/MP3 bytes independently, preserves lossless WAV bytes, and reports exact hashes and measurements. Windows audio probing uses explicit UTF-8 decoding.
- Updates historical Qwen Alternate View attention diagnostics for WanGP's current overrides format without changing that retired workflow's recipe.

Restart WanGP after updating, click **Refresh Midom Capabilities**, and reload Midom's
Project page. Keep Midom and WanGP current; this plugin remains a paired Midom
worker, not a supported standalone API. Fish integration was initially developed
against WanGP v18.17; 0.8.10 source-level tests used WanGP v18.19 (`fdc63bdf`).
It was also exercised through Midom on the GPU workstation. Listening tests produced usable three-speaker dialogue with
both FP8 and INT4, but do not establish reliable voice cloning for every input.

### Fish Audio Review And Limitations

Fish can terminate speech early or reuse a voice across speaker labels even when
all distinct references are correctly routed and encoded. In local tests,
changing the first two reference assignments together with their transcripts
produced successful INT4 and FP8 takes after voice duplication in earlier runs.
That is an observed working arrangement for those inputs, not a proven general
fix; seeds also varied. The Bridge does not automatically reorder voices.

Audition every take for completeness, speaker identity, names, numbers, and
performance. Native EOS and verified conditioning do not prove that all words
were spoken or that voices were reproduced faithfully. Midom owns Keep/Reject
review. A new take is a deliberate new generation, not an automatic retry.

Select contracts explicitly within the chosen checkpoint. V3 uses
`fish_drama3_tts_v3`, `standard_v1`, `reviewable_audio_v1`, and
`fish_audio_240s_50mib_v1`; its independent artifact limit is 240 seconds,
52,428,800 bytes, and 10,584,000 decoded mono samples at 44.1 kHz. V2 retains
`fish_audio_180s_50mib_v1` and 7,938,000 samples. Reviewable claims omit
`output.max_duration_seconds`. There is no contract, checkpoint, profile, or
format fallback. Historical v1 jobs keep their existing strict acceptance.

The automated suite passed 1,164 tests before release preparation, with four
native-Windows integration cases skipped on Linux. Coverage includes real
182-second WAV/MP3 artifact delivery through simulated generation sessions,
not GPU inference or an exhaustive voice-quality benchmark.

## Release 0.8.9

- Fixes WanGP v18 API resolution rejection for SenseNova's established high-resolution render adapters and Qwen Image 2.1 Production Scene Integration's `1536x1536` render for `1024x1024` delivery, including both Production contracts.
- Supplies only missing model resolution budgets for the duration of the job and restores the original definitions afterward, including failure and cancellation paths. Explicit WanGP budgets remain authoritative.
- Keeps existing recipes, output dimensions, artifact validation, and protected-pixel restoration unchanged. No Midom contract changes are required.
- Source compatibility was checked against WanGP v18.02 (`57d57dc7`); GPU output quality still depends on the workstation's installed runtime and models. Restart WanGP after installing the updated plugin.

## Production Scope

Midom is built for authored, storyboard-assembled media and controlled visual variations. A spoken audio spine can provide the timing and narrative framework for short shots and carefully curated cuts. Personalized Media is a future extension of that authored framework, not a blanket guarantee of automatic production.

Multi-Camera Storyboards organize continued speech or dialogue into reviewed coverage, alternate angles, and frequent cuts. They do not guarantee frame-perfect synchronization between independently generated views or faithful reconstruction of a continuous recorded performance.

Midom is not a precision rotoscoping or footage-preserving background-replacement system. Reimagining a character and setting generatively is different from retaining an exact recorded person, costume, and performance while seamlessly replacing the environment. Long-video segmentation makes processing manageable; it does not establish identity, motion, lighting, or boundary continuity across generative segments.

Experimental matte tools below produce reviewable intermediate assets. Their availability does not imply production-quality extraction of arbitrary footage, especially motion-blurred hair, translucent clothing, or subjects against similarly colored backgrounds. Deterministic compositing remains useful with suitable prepared assets, but continuous-performance location replacement is outside Midom's intended production scope.

## Midom Media Generation Examples

These Midom Blog posts show the kinds of organized media workflows this bridge is designed to support:

- [The New Office Media Department Is Already in the Office](https://midombot.com/b1/blog/MI/the-new-office-media-department-is-already-in-the-office)
- [Media Storyboards: Guided Video Production, Even if Your First Customer Is a Caveman](https://midombot.com/b1/blog/MI/media-storyboards-guided-video-production-even-if-your-first-customer-is-a-caveman)
- [Video Collection Events](https://midombot.com/b1/blog/MI/video-collection-events)

## What This Plugin Does

- Pairs one local WanGP process with one or more Midom project worker records.
- Stores each pairing as an independent connection context with its own worker id, token, organization id, project id, user id, token expiry, and capabilities revision.
- Reports curated image, voice-audio, music/sound, video, and local media-processing capabilities to Midom.
- Polls Midom for queued jobs and claims at most one active local WanGP job at a time.
- Downloads only job-scoped inputs through Midom worker routes.
- Validates each claimed job against a local model-specific contract before calling WanGP internals.
- Runs generation through a background-safe WanGP session.
- Runs selected deterministic FFmpeg media-processing jobs locally for paired Midom projects.
- Uploads generated artifacts with SHA-256 metadata.
- Reports progress, completion, failure, heartbeat, revocation, and disconnect status through Midom worker APIs.

The plugin is outbound-only. It does not expose an inbound local API.

## Architecture

Midom owns:

- User identity and project membership.
- Worker pairing codes and scoped worker tokens.
- Job creation and job queueing.
- Project file storage and artifact validation.
- Server-side authorization, leases, revocation, rate limits, and audit logs.

This plugin owns:

- Local WanGP worker configuration.
- Capability reporting.
- Job polling and explicit claim.
- Local input validation and WanGP settings mapping.
- WanGP execution.
- Local FFmpeg processing for supported non-AI media jobs.
- Artifact discovery and upload.
- Local stop/disconnect controls.

The security boundary is Midom's server-side worker authorization and artifact validation, not the Python plugin. Open-source users can modify the plugin, so Midom must treat all worker requests as untrusted.

## Installation

1. Install and verify WanGP normally.
2. Copy or clone this repository into the WanGP plugins directory:

   ```text
   Wan2GP/plugins/Midom-at-AWS-worker-bridge/
   ```

3. Start or restart WanGP.
4. Open the WanGP UI and select the `Midom Remote Worker` plugin tab.
5. In Midom, create a project worker pairing code for the project you want this WanGP machine to serve.
6. Open `Project Pairing Setup` in the plugin tab and enter:
   - Midom API Base URL.
   - Pairing Code.
   - Machine Name.
   - Under `Development Connection Settings`, enable a local HTTP checkbox only if you are intentionally using localhost/private LAN HTTP.
7. Click `Pair Project & Start Worker`.

### Worker Panel

The panel header shows the loaded plugin version from `plugin_info.json`. Restart WanGP after copying updated plugin files: an already-running plugin continues to report its loaded version.

`Worker Status` shows a manually refreshed snapshot of the worker state, active project/job, processing stage and progress, and the last successful heartbeat for each paired project. Heartbeat errors are reported separately for each connection; a generation failure is not itself a connection failure. Timestamps are UTC. Click `Refresh Status & Log` to obtain a current snapshot; the panel does not automatically refresh.

`Project Pairing Setup` starts expanded when unpaired and collapsed when pairings already exist. Routine worker controls remain outside setup:

- `Start Worker` starts accepting work. `Stop Worker & Cancel Current Job` requests cancellation as well as stopping the worker; it does not finish the current job first. The button shows `Stopping...` and is disabled while shutdown is pending.
- `Refresh Midom Capabilities` reports currently supported capabilities to Midom. In long-idle standby, this action becomes `Wake Worker` and resumes normal polling instead.
- Existing pairing removal and Event Video Processing keep-awake controls retain their previous behavior.

The plugin writes local pairing state to:

```text
worker_config.json
```

The file contains scoped worker credentials. The plugin attempts to save it with `0600` permissions. Do not publish or share this file.

## HTTP And HTTPS

HTTPS is required for normal use.

HTTP is allowed only for explicit development modes:

- Localhost development.
- Private LAN / tailnet development.

The plugin validates the URL and rejects embedded credentials, query strings, fragments, and URL parameters. Public or production Midom deployments should use HTTPS.

## Pairing And Multi-Project Use

Pairing codes are generated in Midom and are project-scoped.

The current multi-project behavior is:

- One local WanGP process.
- Multiple stored project pairings are allowed.
- Pairings must use the same Midom API base URL.
- Pairings must belong to the same Midom user.
- Each pairing has its own worker token and project scope.
- The local WanGP engine runs one active job total.
- Jobs from different paired projects share the local execution queue.
- Non-active sibling pairings report a generic busy message while another project owns the active generation.

If Midom revokes a worker token, the plugin removes that stale local pairing when it receives HTTP 401/403 for non-active pairing operations. A valid sibling pairing can continue running.

## Supported AI Models And Local Processing

The exact model list is reported to Midom at pairing and capability update time. Midom should show only models reported by the worker and allowed by Midom's server-side model policy.

For model-selection advice, WanGP download names, strengths and limitations,
see [Choosing WanGP Image Models For Midom](docs/midom-wangp-image-model-guide.md).
For speech, voice conversion, music and sound effects, see
[Choosing WanGP Voice, Music And Sound Models For Midom](docs/midom-wangp-audio-model-guide.md).

### Image Generation

Flux 2 family:

- `flux2_dev`
- `pi_flux2`
- `flux2_klein_4b`
- `flux2_klein_9b`

Qwen Image family:

- `qwen_image_20B`
- `qwen_image_edit_20B`
- `qwen_image_edit_plus_20B`
- `qwen_image_edit_plus2_20B`
- `qwen_image_21_7B`
- `qwen_image_layered_20B`

Z-Image family:

- `z_image`
- `z_image_base`
- `z_image_control`
- `z_image_control2`
- `z_image_control2_1`

SenseNova family:

- `sensenova_u1_5_8b_mot`
- `sensenova_u1_6_8b_mot`

Important image behavior:

- Ordinary image models are capped at 6 outputs.
- `qwen_image_layered_20B` is capped at 9 total outputs.
- Qwen Image Layered uses one raw control image and returns an ordered layer set.
- For Qwen Image Layered, artifact index `0` is the source/reconstruction echo and artifact indexes `1..8` are editable decomposition layers.
- Qwen Edit Plus control images are edit/conditioning inputs, not pure pose/depth guides. A control image with a competing subject can affect subject identity.
- Qwen Image 2.1 supports text generation, primary-image editing, and up to 10 explicitly ordered reference images in its standard 40-step profile.
- Qwen Image 2.1 reference modes are `none`, `primary_image_edit`, and `ordered_reference_images`; reference-bearing jobs use zero-based `sequence` values so `<image1>`, `<image2>`, and later references remain deterministic.
- Qwen Image 2.1 Midom jobs disable WanGP prompt enhancement and KV Cache. RGB remains the default for text generation and ordinary reference editing. Native transparent output is enabled only by an explicit, capability-gated RGBA contract or the curated Character Asset variation contract.
- Qwen Image 2.1 supports the curated `qwen21_masked_edit_v1` local-edit contract with one masked source image, zero or one supporting reference image, and one opaque binary PNG mask. The primary source is Qwen image slot 1 and the optional supporting reference is passed as image slot 2.
- Supporting references are context-only and may use different dimensions. The mask applies only to the primary source. Black pixels are protected and white pixels are editable; alpha-only, gray, mismatched source/mask sizes, and unconfirmed full-white masks are rejected.
- Masked editing offers `masked_denoising` (Standard) and `lanpaint_5` (Refined), both with the user-facing `balanced` strength. It is intentionally restricted to the 40-step Standard profile; Viggle and Pruna masked editing are not advertised or silently substituted.
- Qwen Image 2.1 renders `1280x720` internally at `1280x736` and `720x1280` internally at `736x1280`, then center-crops to the exact requested dimensions without stretching.
- For masked portrait or landscape edits, the Bridge applies identical centered geometry to source and mask: source padding replicates edge pixels while mask padding remains black/protected. Final output is an RGB PNG cropped back to the requested delivery dimensions.
- Qwen Image 2.1 supports the curated `qwen21_outpaint_v1` Generative Reframing workflow with one source image and an explicit source rectangle in final delivery pixels. The technical contract retains its historical outpaint identifier for compatibility, but this is not pixel-preserving outpainting. The Bridge preserves aspect ratio, never upscales, and rejects placements that differ from its independently calculated fit or extend outside the output canvas. The rectangle positions the conditioning source; Qwen may recompose or alter source content in the generated result.
- Generative Reframing uses a Bridge-prepared Red Canvas so exact Midom conditioning placement is not altered by WanGP percentage margins or margin quantization. It is restricted to the 40-step Standard profile, RGB PNG output, and the four advertised Qwen Image 2.1 delivery resolutions.
- Qwen Image 2.1 supports `qwen21_scene_integration_v1` for scene-level composite refinement. Draft Integration accepts one flattened `scene_composite` and uses the current delivery-resolution full-scene route for fast exploration; it can reinterpret any part of the frame.
- Production Integration accepts one RGB `location_plate`, one positioned RGBA `placed_asset`, and one opaque binary `integration_matte`. The Bridge composites the inputs deterministically, renders at a larger internal canvas, then restores every black/protected matte pixel from the original composite after Qwen returns. This protects faces and other excluded details from model reinterpretation while allowing shadows and edge integration inside the white matte.
- Production Integration currently renders `1280x720` delivery through `1920x1088` and `720x1280` through `1088x1920`, then center-crops/downscales to delivery size. It is Standard-only, returns one RGB PNG, and records composition placement, input hashes, matte statistics, internal canvas geometry, and protected-pixel verification in completion provenance.
- The backward-compatible `qwen21_scene_integration_v2` flattened Production profile accepts one delivery-sized RGB PNG `scene_composite` plus one opaque binary PNG `integration_matte`. Midom owns the multi-layer rasterization, overlap/occlusion-aware matte union, and layer manifest. The Bridge validates the flattened inputs, limits the editable matte to 60% of the delivery canvas, uses the same larger internal production render, and restores all protected black-matte pixels exactly from the composite before upload.
- Both Production contracts render `1024x1024` delivery internally at `1536x1536`. For WanGP v18 definitions missing an explicit resolution budget, the Bridge temporarily declares the established Production render budget during submission and generation, then restores the original definition. Other Qwen workflows and explicit WanGP budgets remain unchanged.
- The experimental `qwen21_atmosphere_overlay_v1` operation creates a separate, full-frame RGBA atmosphere layer from one `scene_image` reference. It is intended for haze, light diffusion, tint, bloom, fog, and particles, not for source-preserving relighting or final scene compositing. The Standard-only 50-step, guidance-8 route returns one lossless PNG and rejects outputs without enough semi-transparent alpha or with too much opaque coverage.
- Qwen Image 2.1 reports versioned Image Visual Variations contracts. `qwen21_visual_variation_v1` uses an isolated 50-step, guidance-8 Standard recipe for Character Asset RGBA and Location Plate RGB modes, with 1-10 candidate outputs.
- `qwen21_visual_variation_v2` adds Prop Asset RGBA: one authoritative source image plus up to two ordered supporting references, one output per durable Midom child job, and Standard only. It accepts only the `keep_all` reference-background policy: no masks, controls, or background-removal preprocessing. Its prompt wrapper requests a complete isolated prop with no stage, floor, cast shadow, or unrelated person, then requires meaningful native alpha in the PNG result.
- `qwen21_visual_variation_v3` adds Dressed Set RGB: one authoritative staged-scene source image plus up to two ordered supporting references, and one output per durable Midom child job. It accepts only the `keep_all` reference-background policy and uses a separate scene-level prompt wrapper that treats performers, props, staging, lighting, and shadows as one generative composition; it does not promise source-pixel preservation, deterministic camera rotation, or guaranteed retention of every source element.
- Visual Variations accept one authoritative `source_image` plus up to two ordered `supporting_reference_image` inputs. Supporting references declare a bounded purpose such as identity, wardrobe, accessory, prop, location, composition, lighting, atmosphere, or style.
- The `keep_all` reference-background policy preserves every input. `remove_supporting_backgrounds` maps to WanGP's background-removal preprocessor while retaining `KI` reference semantics, so sequence 0 remains untouched and only supporting references have their backgrounds removed. Primary-source background removal is not advertised.
- Qwen Image 2.1 supports the capability-gated `qwen21_native_rgba_v1` isolated-asset contract for Standard text-to-image, one-source primary editing, and ordered editing with up to three references. The Bridge adds the native transparency prompt instructions, enables RGBA only for that job, and requires a lossless PNG containing both fully transparent and fully opaque pixels.
- Native RGBA completion metadata records ordered input hashes, user and expanded prompts, runtime recipe details, delivery-crop geometry, final SHA-256, and zero/partial/opaque alpha statistics. RGB, JPEG, all-opaque RGBA, malformed PNG, unsupported dimensions, and accelerated RGBA requests fail instead of falling back.
- Character Asset and Prop Asset variations use `native_alpha_cleanup_review_v1`: valid RGBA output with alpha-0 and alpha-255 pixels is reported as `passed_native_alpha`; useful soft alpha that lacks alpha-0 pixels is uploaded unchanged as `needs_cleanup`. All-opaque or otherwise unusable alpha still fails. Midom may create a separately saved cleaned derivative after user review; the generated PNG remains immutable.
- The optional Qwen Image 2.1 Viggle Turbo v0.2.1 profile runs at 6 steps and supports at most 3 ordered references. It is reported only when its local LoRA is installed and does not support negative prompts.
- The optional Qwen Image 2.1 Pruna v0.1 profiles run at 8 steps for balanced speed and quality or 5 steps for the shortest Pruna runtime. Both support at most 3 ordered references, use WanGP's Pruna scheduler, and do not support negative prompts.
- Qwen Image 2.1 accelerator profiles remain limited to RGB generation and ordinary RGB reference-edit workflows. Accelerated reframing, RGBA, structural control, and accelerated masked editing are not advertised without separate validation.
- Z-Image control variants are better suited for structure/layout control from pose, depth, edge, or raw control inputs.
- SenseNova U1.5 and U1.6 support high-resolution text-heavy layouts and infographics; the bridge renders Midom delivery sizes through a larger internal render and center-crop/downscale adapter for text quality. U1.6 is a separate selection, not a silent replacement for U1.5.
- SenseNova landscape and portrait delivery currently render internally at `5440x3072` and `3072x5440` respectively, then return the requested Midom-visible size.
- WanGP v18 API resolution validation uses a generic 1080p ceiling when a model omits its resolution budget. For SenseNova only, the Bridge temporarily declares the existing internal-render budget for the whole job, then restores the original model definition. Explicit WanGP model budgets are respected; no global configuration or output dimensions are changed.
- SenseNova Midom jobs force WanGP KV Cache to `Disabled` for the current high-resolution quality/stability baseline.
- The U1.5 accelerator profile retains its official 8-step LoRA with the tested 12-step Midom fast setting. U1.6 has distinct official 8-step and 4-step profiles with its own matching LoRAs. Both versions use WanGP's shared `sensenova_u1_5_8b_mot` LoRA directory.
- U1.6 submits a multiline brief as one FG prompt. Self-correction defaults to Disabled; 0.8.16 adds the separately negotiated Automatic/Always Review contract with one final image. Text Fix Edit and Keep Draft are not exposed.

Supported image output types:

- PNG
- JPEG
- WebP

Qwen Image 2.1 first-pass jobs always deliver PNG even if the local WanGP image-output preference is JPEG or WebP.

Curated image resolutions include:

- `768x768`
- `1024x1024`
- `1280x720`
- `720x1280`
- `2048x2048` for SenseNova delivery

### Voice Audio Generation

`index_tts2`

- Voice-clone TTS.
- Single-reference mode.
- Optional emotion-reference mode.
- Two-speaker dialogue mode with `Speaker 1:` / `Speaker 2:` script blocks.
- Prompt processing modes: full prompt, split by non-empty lines, split by paragraphs.

`chatterbox`

- Single-reference voice-clone TTS.
- Requires one reference audio file.
- Exposes language, exaggeration, and pace controls.
- Prompt processing modes: full prompt, split by non-empty lines, split by paragraphs.
- Chatterbox prompt chunks should remain short; Midom validates the stricter chunk rules.

`dramabox_audio`

- Dialogue-first voice generation.
- Uses two uploaded voice anchors.
- Accepts `Speaker N:` script blocks.
- Supports N scripted speakers with a first-pass practical cap of 8 speaker labels.
- Outputs one concatenated dialogue audio artifact.

`fish_drama3` / `fish_drama3_int4`

- In WanGP, select **TTS Fish Audio Drama 3** or **TTS Fish Audio Drama 3 INT4 Experts**. Both variants share ordinary model components; INT4 reduces routed-expert memory requirements, not the dialogue feature set.
- Generate a new voice without a recording, clone one voice, or perform dialogue with zero through three cloned voice references.
- Script labels support Speakers 1-16; only Speakers 1-3 can receive cloned references. Other voices are model-selected.
- Use short performance directions such as `[warm and welcoming]` at line starts. Exact wording remains Midom-owned.
- Each reference must contain 3-30 seconds of audio and its exact transcript. Reference sample rate must be at least 16 kHz.
- One WAV or explicitly requested MP3 per job; native speech is 44.1 kHz mono. Generation ceilings are 1-120 seconds for v1/v2 or 1-180 seconds for explicit v3, not an exact-length promise.
- With explicit v2/v3 reviewable-audio contracts, valid takes can exceed the generation ceiling within their independent 180/240-second safety bounds. Silence/length termination and overruns beyond the 0.25-second warning deadband are reported for review, not silently discarded or repaired. V1 jobs keep their original strict behavior.
- The initial Bridge profile generates the complete script in one pass. Native line-chunking is not yet exposed.
- A normal model ending does not prove every name, number, or disclaimer was spoken correctly; review generated speech.
- Model downloads can be substantial. Runtime depends on system RAM, CPU memory bandwidth, GPU, and configured engine. No global BF16 setting is required by this integration.
- Midom owns licensing and consent controls. The Bridge does not make a commercial-eligibility determination.

### Voice Conversion

`seedvc_voice_replacement`

- Converts an existing spoken source audio into a target reference voice.
- Not text-to-speech.
- No prompt, no prompt splitting, no dialogue script, no duration control.
- Requires exactly one `source_audio` input and one `reference_audio` input.
- First pass maps to WanGP `seedvc_one_speaker`.
- Reported only when the local WanGP SeedVC audio processor is configured for `v1.0 Speech`. Singing and v2 Speech are not supported by this Bridge route.
- Source audio first-pass cap: 120 seconds.
- Target reference audio max: 25 seconds.

### Music And Sound Generation

`stable_audio3_small_music`

- Prompt-generated music beds, loops, ambience, and soundtrack-style audio.
- Maps internally to WanGP `stable_audio3_small`.
- Output count is 1.

`stable_audio3_small_sfx`

- Prompt-generated sound effects, impacts, transitions, foley, UI sounds, and other short non-speech audio.
- Output count is 1.

`ace_step_v1_5_music`

- Instrumental music generation.
- First pass is instrumental-only.
- Midom prompt maps to WanGP music caption / `alt_prompt`.
- Lyrics are fixed to `[Instrumental]` for the first pass.
- Optional controls include BPM, key scale, time signature, and language when reported by the worker.
- When an INT8 ACE-Step checkpoint is running through Comfy Kitchen, the Bridge temporarily uses WanGP's PyTorch INT8 backend for that job to accommodate ACE-Step layers whose dimensions are unsupported by the accelerated GEMM kernel. The previous INT8 backend is restored when generation finishes; BF16 and non-Comfy-Kitchen configurations are unchanged.

`ace_step_v1_5_xl_music`

- Separate song model: explicit supplied lyrics or instrumental mode plus a
  music description; optional BPM, key, meter, language and seed.
- Exact `ace_step_v1_5_xl` preset, eight steps, no planner. MP3 only, 48 kHz
  stereo; one output, no references or covers.
- Requested duration is 5-360 seconds, default 30. Independent output safety
  caps are 362 decoded seconds and 80 MiB, not an exact-duration requirement.
- Actual duration and hashes are recorded. Lyrics are not certified complete;
  valid takes remain available for human review without duration warnings.
- Requires corresponding Midom song UI/claim support and refreshed capabilities.

Other audio output is truthful per worker:

- MP3 is reported only when ffmpeg/libmp3lame transcoding is available.
- WAV is reported when MP3 output cannot be guaranteed.

### Video Generation

`longcat_avatar_v1_5`

- Talking avatar / lip-sync video.
- One reference image.
- One driving audio input.
- Duration follows driving audio up to 20 seconds.
- Curated resolutions:
  - `832x480` compatibility mode.
  - `1280x720` landscape.
  - `720x1280` portrait.

`ltx2_22B_1_1`

- LTX-2.3 audio-guided video.
- One start image.
- One driving audio input.
- Optional Ending Image Target for ordinary audio-guided jobs.
- Duration follows driving audio up to 20 seconds.
- Curated resolutions:
  - `1280x720`
  - `720x1280`
- Optional sync profile:
  - `standard`
  - `omninft_rl_lora_sync` / Better Audio-Video Sync, reported only when the local OmniNFT RL-LoRA is installed.

`ltx2_25_22B_distilled`

- LTX-2.5 Distilled audio-guided video.
- One start image.
- One driving audio input.
- Optional Ending Image Target for ordinary audio-guided jobs.
- Duration follows driving audio up to 20 seconds.
- Curated Midom delivery resolutions:
  - `1280x720`
  - `720x1280`
- Model-native stride dimensions are hidden by the bridge-side delivery adapter.
- Optional sync profile:
  - `standard`
  - `omninft_rl_lora_sync` / Better Audio-Video Sync, reported only when the local OmniNFT RL-LoRA is installed.

LTX prompt-generated soundtrack generation:

- The Bridge implements fixed-duration start-image generation with native LTX prompt-generated audio for both LTX model IDs.
- This route uses `audio_video_mode=prompt_generated_audio`, `duration_mode=fixed_seconds`, an explicit duration from 1 through 20 seconds, `audio_prompt_type=""`, and no audio or control-video guide.
- Generated MP4 output must contain a real audio stream aligned with the video and must not be digitally silent.
- Both `ltx2_22B_1_1` and `ltx2_25_22B_distilled` advertise `prompt_generated_audio=true`, allowing Midom to offer fixed-duration generation without a supplied soundtrack.
- Windows FFprobe and FFmpeg diagnostics are decoded as UTF-8 with replacement for malformed metadata bytes, preventing non-ASCII output metadata from causing a false missing-stream failure.

LTX control-video mode:

- Supported model ids:
  - `ltx2_22B_1_1`
  - `ltx2_25_22B_distilled`
- One start image.
- One normalized control video with embedded audio.
- Optional separate driving audio, when Midom needs explicit storyboard/card audio provenance and reliable LTX conditioning.
- No Ending Image Target in the first control-video pass.
- Duration is bounded by control-video audio/video duration and capped at 20 seconds.
- Control modes:
  - Human motion.
  - Human motion aligned.
  - Depth.
  - Canny edges.
- Raw control video is not exposed in the first Midom pass.

`i2v_2_2_Enhanced_Lightning_v2_svi2pro`

- Wan2.2 SVI 2 Pro cinematic image-to-video.
- One start image.
- Optional Ending Image Target.
- Fixed duration from 1 to 30 seconds.
- Curated resolutions:
  - `1280x720`
  - `720x1280`

`minimax_h3_fl2va_hyperflow`

- MiniMax H3 FL2VA HyperFlow Flash 14B, supplied-soundtrack route only.
- Requires one start image and one 5-15-second audio segment; accepts an
  optional ending image. Generation follows the measured recording rather
  than inventing speech or stretching it to a target duration.
- Explicit `h3_fl2va_soundtrack_v1` contract, `hyperflow_6_step` speed profile,
  `fit_to_driving_audio_max_15` duration mode, and Standard sync only.
- Six-step Euler, one phase, no accelerator LoRA, no worker LLM enhancement.
- Renders 32-aligned overscan, then center-crops to exact `1280x720` or
  `720x1280` at 24 fps. Conditioning-only audio padding covers H3's frame grid;
  the ending anchor targets the retained timeline, not the padding tail.
- Final H.264/AAC MP4 uses the original supplied recording as its soundtrack;
  AAC delivery encoding is not byte-identical to the input recording.
- No control video, aligned human motion, general image references, voice
  references or prompt-generated audio is exposed by this first integration.
- Lip sync and identity are reviewed qualities, not guaranteed outcomes.
  Matching Midom integration and joint GPU testing remain necessary.

Video output is MP4.

### Local Media Processing

Local media-processing capabilities are reported separately from AI generation. These jobs still use the same Midom worker pairing, token, candidate polling, claim, input download, progress, artifact upload, complete, fail, disconnect, and revoke routes.

Most local media-processing operations below are deterministic FFmpeg work. FlashVSR Crop Detail Restoration and the experimental segmentation/matting processors use learned models; a media-processing job is not necessarily deterministic or source-preserving. All share the local worker lifecycle so project-owned hardware can take work off the shared Midom server.

#### Experimental Video Matte Tools

These are separate typed operations, not a complete background-replacement service. Availability is reported from the installed local dependencies. Review outputs before using them in composition.

`sam_seed_mask_processor`

- Operation `generate_video_matte_seed_mask`, contract `video_matte_click_seed_v1`, profile `sam_vit_h_click_seed_v1`.
- Explicit legacy SAM ViT-H, independent of WanGP's global Mask Generator selection; requires `mask/sam_vit_h_4b8939_fp16.safetensors`.
- Accepts one authoritative RGB PNG frame zero at `1280x720` or `720x1280`, with delivery-pixel positive/negative clicks. Supports 1-32 positive and 0-32 negative clicks.
- Stateless: no stored click session, UI state, SAM3 substitution, or temporal propagation.
- Returns one binary grayscale PNG with typed role `target_seed_mask`: black background, white target, both values required, no alpha semantics.
- Midom owns frame preparation, click editing, preview, refinement, and approval. Selection clicks are hints; the returned silhouette still requires review.

`matanyone_v2_processor`

- Operation `extract_video_alpha_matte`, contract `matanyone_v2_alpha_matte_v1`, profile `matanyone_v2_seeded_v1`.
- Explicit MatAnyone v2, independent of the global Mask Generator version; requires WanGP's `mask/config.json`, `mask/matanyone2.safetensors`, FFmpeg, and FFprobe.
- Accepts one physically oriented H.264 MP4 at 24 fps, `1280x720` or `720x1280`, up to 30 seconds, plus one reviewed opaque binary PNG seed mask at matching dimensions.
- Seed frame must be zero. White selects the target; black is background. Empty/full-frame seeds and nonzero rotation metadata are rejected.
- Forward propagation only; no bidirectional tracking or cross-segment chaining contract.
- Returns one silent grayscale H.264 review MP4 with typed role `alpha_matte_video`, retaining soft matte values. It is not an alpha-bearing video container.

`ltx25_alpha_matte_processor`

- Experimental operation `extract_video_alpha_matte`, contract `ltx25_alpha_matte_v1`, profile `ltx25_alpha_gen_windowed_v1`.
- Requires the LTX 2.5 Distilled runtime and `ltx-2.5-22b-ic-lora-alpha-gen-0.9.safetensors` in WanGP's `loras/ltx2` directory.
- Uses raw source-video conditioning, a neutral prompt, 145-frame windows, and 25-frame overlap for clips up to 30 seconds at 24 fps.
- Uses the established LTX overscan adapter: `1280x720` renders internally at `1280x768`; `720x1280` at `768x1280`. Source preparation and final centered cropping use the same geometry; output is not stretched to fit.
- Returns one silent grayscale H.264 MP4 with typed role `alpha_matte_video`, requested delivery dimensions, and geometry/crop provenance.
- Stage/progress logging covers preparation, submission, inference callbacks, finalization, and upload. Bridge-private `_midom_*` metadata stays local and is not submitted as WanGP model settings.
- This is generative matte estimation, not guaranteed frame-perfect extraction. Fast-motion testing exposed temporal alignment and detail failures; it remains experimental research rather than a production quality reference.

`event_video_ffmpeg_processor`

- Deterministic Video Collection Event processing, not AI generation.
- Reported separately from WanGP AI model capabilities under `media_processing`.
- Requires local FFmpeg and FFprobe.
- First pass accepts one `source_video` input plus optional orientation-specific `overlay_png` and `bumper_image` inputs.
- Uses existing claimed-job input download routes and canonical worker job input ids.
- Produces exactly one browser-friendly H.264/AAC MP4 artifact with the `mobile_public_720p` profile.
- Preserves/corrects source orientation, applies matching portrait/landscape branding assets when configured, optionally appends a still-image bumper, and optimizes the MP4 for web playback.
- Validates source duration, overlay/bumper dimensions, output MP4 bytes, exact output dimensions, H.264/AAC streams, duration bounds, and rotation metadata before upload.
- Applies local FFmpeg subprocess timeouts and cancellation handling so a stuck encode does not hold a claimed job indefinitely.

Midom remains responsible for poster generation, captions, moderation, approval, publication, gallery visibility, and final artifact validation.

`storyboard_ffmpeg_processor`

- Durable Storyboard FFmpeg processing for paired Midom projects.
- Used by Multi-Camera Storyboards and Media Storyboards when Midom routes eligible operations to a paired worker.
- Lets card-level and assembly-level video work continue after a browser tab is closed or refreshed.
- Produces one typed artifact per job. Most operations return H.264/AAC MP4; driving-audio and transcription-audio preparation return MP3.
- Uses the existing claimed-job input download route and canonical `inputs[].input_id` values.
- Validates downloaded input MIME types by input role before processing.
- Reports progress while FFmpeg runs, applies subprocess timeouts, and terminates FFmpeg on cancellation.

Currently advertised operation types include:

- `multicam_card_pass_through_take`
- `multicam_card_trim_take`
- `multicam_card_overlay_take`
- `multicam_final_assembly`
- `multicam_optimize_video`
- `optimize_video`
- `replace_video_soundtrack`
- `overlay_png_on_video`
- `segmented_media_segment_normalize`
- `segmented_media_extract_range`
- `prepare_control_guided_video_inputs`
- `prepare_driving_audio`
- `prepare_transcription_audio`
- `extract_video_frame`
- `multicam_seekable_mp4`
- `mediastoryboard_card_pass_through_take`
- `mediastoryboard_card_local_video_take`
- `mediastoryboard_card_trim_take`
- `mediastoryboard_card_edge_trim_take`

Storyboard overlay support includes:

- Static rectangle picture-in-picture overlays.
- Animated and interpolated rectangle overlays.
- Animated position, scale, and opacity.
- Fixed-canvas animated scale handling for FFmpeg stability.
- Base-video or overlay-video audio selection.
- PNG and JPEG luminance mattes, where white reveals the overlay, black hides it, and gray partially reveals it.

Storyboard final assembly support includes:

- Ordered segment assembly.
- Per-segment trims.
- Normalization to one output size, frame rate, H.264 video, and AAC audio before concatenation.
- Silent AAC audio fill for no-audio segments.
- Web-ready MP4 output with `+faststart`.

Storyboard optimization support includes:

- H.264/AAC MP4 re-encode.
- `yuv420p` output.
- `+faststart`.
- Optional proportional downscaling by `max_dimension`.
- Configurable CRF, preset, and audio bitrate when sent by Midom.

Storyboard soundtrack replacement support includes:

- Replacing a video's audio with a separate AudioMass or soundtrack export.
- Accepting either audio files or video containers with audio streams for `source_audio` and `soundtrack_audio`.
- Mapping only the audio stream from video-container audio-role inputs.
- Honoring video start offset, soundtrack start offset, requested duration, and optional head/tail silence.
- Tolerating raw segmented WebM `source_video` and `source_audio` inputs for pass-through card renders when Midom supplies per-input or download-header source duration metadata.

Single-video PNG overlay support includes:

- Applying one full-frame `overlay_png` input over one `source_video` input for `overlay_png_on_video`.
- Scaling the PNG to the base video frame, preserving PNG alpha, and applying the requested opacity.
- Repeating the PNG overlay for the requested composition duration.
- Preserving base-video audio only, with compatibility silence when the base has no audio stream.
- Returning one typed artifact: artifact index `0`, role `video`, MIME type `video/mp4`.
- Using Midom-supplied source duration metadata for raw WebM files that lack readable container duration metadata.
- Keeping this as deterministic FFmpeg processing only; it does not call WanGP AI generation models.

### Positioned PNG Overlays

Both original overlay operations are implemented without a worker-side
database or durable outcome journal. Midom owns workflow reliability, retry
policy, receipts and reconciliation; the Bridge executes authorized jobs.

The additive `overlay_png_on_image` / `png_image_overlay_v1` operation uses
`deterministic_image_processing` / `image_overlay_processor` and returns one
typed RGBA PNG (`image`). It uses Pillow and does not require FFmpeg.

The separate `overlay_png_on_video_positioned` /
`positioned_png_video_overlay_v1` operation uses the Storyboard FFmpeg processor
and returns one typed H.264/AAC MP4 (`video`). It preserves physically oriented
source display dimensions and video timing; odd dimensions are rejected, never
silently resized. Existing full-frame `overlay_png_on_video` behavior is unchanged.

Both operations use five anchors, overlay-source-relative scale (1-500%), signed
pixel offsets, clipping, EXIF orientation, and half-to-even rounding. Opacity
below `0.999` adjusts alpha; `0.999` and above leave source alpha unchanged.
Image inputs are limited to 16 MiB / 16,777,216 pixels each; scaled overlays and
output canvases have the same pixel ceiling. Image output is limited to 50 MiB;
video input/output to 80 MiB, with a 120-second source-video timeline ceiling.
Smaller effective limits apply when negotiated. Animated images and arbitrary
commands or generation settings are rejected.

Include **`overlay_processing.py` alongside `plugin.py`** when installing this
implementation. Discovery checks processing dependencies and resource guards,
not writable job-state storage. The processing safeguards include per-process
1.5-GiB address-space guards on Linux, a 1.5-GiB process-tree Job Object guard on
Windows, a 512-MiB scratch budget, cancellation checks, and image/video execution
timeouts of 120/1,800 seconds. These ceilings are safeguards, not throughput guarantees.

Delivery bookkeeping is transient within the active call. The Bridge does not
automatically retry an ambiguous upload/completion or report that ambiguity as
a definite failure. It logs the uncertainty without creating another render or
calling a new recovery API. It does not maintain outcome history across restarts
or independently prevent Midom from redispatching a job. Midom owns those
durable decisions; processing capabilities do not promise end-to-end exactly-once
execution. No proposed new uncertainty-report protocol is implemented.

No SQLite database, local receipt store or durable job journal is required.

### Segmented Capture Normalization

- Normalizing raw browser capture segments, usually WebM, into storyboard-compatible H.264/AAC MP4.
- Exact `1280x720` or `720x1280` output using scale-to-cover crop when requested by Midom.
- Preserving source audio when present, with silent AAC fill when needed for compatibility.
- Tolerating raw segmented WebM files that lack readable container duration metadata by using Midom-supplied per-input or download-header duration metadata.

Segmented range extraction support includes:

- Combining ordered raw capture segment ranges into one continuous, seekable MP4 preview.
- Preserving source audio when present and synthesizing silence only for no-audio segments.
- Matching Midom segment metadata to downloaded inputs by input id/dbfile id rather than download order.
- Tolerating raw segmented WebM files that lack readable container duration metadata by using per-segment Midom timing metadata.

Control-guided video input preparation support includes:

- Assembling ordered `control_video_source` ranges into one normalized MP4 control video.
- Assembling ordered `driving_audio_source` ranges independently when Midom declares a separate driving-audio artifact.
- Returning typed artifacts: artifact index `0` role `control_video`, and optional artifact index `1` role `driving_audio`.
- Using Midom-supplied source duration metadata for raw segmented WebM files that lack readable container duration metadata.
- Keeping this as deterministic media preparation only; it does not call WanGP AI generation models.

Driving-audio preparation support includes:

- Assembling ordered `driving_audio_source` ranges into one MP3 for audio-guided video models.
- Accepting audio files or video containers with audio streams, including raw segmented WebM captures.
- Trimming each source with Midom-provided source-local offsets, resetting timestamps, normalizing to 48 kHz stereo, and concatenating in declared sequence.
- Adding bounded head/tail silence once around the completed audio sequence when requested.
- Returning one typed artifact: artifact index `0`, role `driving_audio`, MIME type `audio/mpeg`.
- Using Midom-supplied source duration metadata for raw segmented WebM files that lack readable container duration metadata.
- Keeping this as deterministic audio preparation only; it does not call LongCat, LTX, or any other AI generation model.

Transcription-audio preparation support includes:

- Extracting full-duration audio from one `transcription_source` input for Midom's Transcribe Spoken Media workflow.
- Accepting video containers with audio streams, including raw segmented WebM captures.
- Encoding one transient MP3 with `libmp3lame`, 16 kHz mono, and 96 kbps.
- Returning one typed artifact: artifact index `0`, role `transcription_audio`, MIME type `audio/mpeg`.
- Using Midom-supplied source duration metadata when WebM duration metadata is missing, while still requiring a real audio stream.
- Keeping this as deterministic FFmpeg preprocessing only; it does not perform speech recognition or create transcript text.

Source video frame extraction support includes:

- Extracting a source-accurate PNG frame from one `source_video` input.
- Seeking on the original source timeline and decoding to the requested timestamp rather than returning only a nearby keyframe.
- Honoring FFmpeg autorotation so portrait videos with rotation metadata produce portrait PNGs.
- Preserving the requested source display dimensions exactly, without resizing to AI-generation presets.
- Returning one typed artifact: artifact index `0`, role `frame_image`, MIME type `image/png`.
- Using Midom-supplied source duration metadata for raw WebM files that lack readable container duration metadata.
- Keeping this as deterministic FFmpeg processing only; it does not call WanGP AI generation models.

`flashvsr_image_processor`

- Provides the optional final Restore Detail step for Midom Crop & Upscale Image.
- Accepts exactly one already-cropped, RGB PNG `source_image` with role `crop_upscale_derivative` at `768x768`, `1024x1024`, `1280x720`, or `720x1280`.
- Runs WanGP FlashVSR through its native x2 postprocessor, then deterministically Lanczos-resizes the result back to the same selected Crop & Upscale canvas.
- Offers explicit v1.1 and, on compatible WanGP installations, Plus Turbo profiles; model families are never silently substituted. The existing profile remains the default selection for Midom.
- Returns exactly one typed RGB PNG: artifact index `0`, role `restored_crop_image`, MIME type `image/png`.
- Does not reconstruct or reinsert a region into the original image, accept alpha/masks/references/prompts, or promise source-pixel preservation. It creates a new generative detail-restoration derivative at the selected crop canvas size.
- Reports source and final hashes, native intermediate dimensions, selected profile/model/precision, decoder/backend settings, loaded-model verification, available checkpoint/runtime diagnostics, and Lanczos post-resize provenance.

## WanGP Asset Requirements

The local WanGP operator is responsible for installing and testing WanGP models, model assets, and accelerator LoRAs.

The plugin detects and reports capabilities. It does not install arbitrary model assets or LoRAs in response to Midom jobs.

Some capabilities appear only when local runtime support is available:

- SeedVC appears only when WanGP SeedVC is enabled in a compatible speech mode.
- MP3 output appears only when ffmpeg/libmp3lame transcoding is available.
- LTX Better Audio-Video Sync appears only when the required OmniNFT LoRA is installed.
- Qwen Lightning accelerator profiles appear only when the required local Qwen accelerator files are installed.
- Qwen Image 2.1 Fast - 6 steps appears only when the Viggle Turbo v0.2.1 LoRA is installed under WanGP's `loras/qwen21` directory.
- Qwen Image 2.1 Pruna 8-step and 5-step profiles appear independently when their matching `p_qwen_image_2.1_*step_v0.1.safetensors` files are installed under WanGP's `loras/qwen21` directory.
- FlashVSR Crop Detail Restoration appears only when the FlashVSR extension is enabled and its native `flashvsr*2` postprocessor validates locally. Install and configure FlashVSR through WanGP before refreshing worker capabilities.

## Basic Use

1. Start WanGP on the GPU workstation.
2. Open the `Midom Remote Worker` plugin tab.
3. Pair the worker to a Midom project with a fresh Midom pairing code.
4. Click Refresh Midom Capabilities after changing local WanGP model configuration or installing new supported assets.
5. Start the worker loop if it is not already running.
6. Queue media generation jobs from Midom.
7. Monitor progress in Midom or in the plugin log panel.
8. Disconnect a project pairing when that project should no longer use this worker.

If the worker has been idle for a long time, the plugin gradually backs off polling. After long-idle standby, use the local Wake Worker button before expecting immediate job pickup.

For live Video Collection Events, use Event Video Processing Keep Awake before the upload window starts. The 4h, 8h, and 12h keep-awake buttons are local-only controls that keep compatible Event Video Processing pairings out of long-idle standby so Midom can queue bursty event uploads to the local processor instead of immediately falling back to hosted processing. Disable it after the event window if normal idle standby behavior is preferred.

For existing human-facing Storyboard FFmpeg work, Midom decides whether a job is eligible for a paired worker. If a compatible worker is available, Midom can route card rendering, overlay, trimming, final assembly, optimization, and soundtrack replacement jobs to this plugin; otherwise Midom can run its existing hosted fallback path. The additive external-agent positioned-video contract is different: it requires a compatible paired worker and never permits hosted video fallback. Midom owns bounded hosted image processing and worker-selection policy; the Bridge itself does not dispatch hosted jobs.

## Troubleshooting

SeedVC does not appear:

- In WanGP, open Configuration > Extensions > Audio Postprocessors > SeedVC.
- Select `v1.0 Speech` and save the configuration. WanGP's default singing mode does not enable this speech-only Bridge route; the Bridge does not change that selection automatically.
- Click Refresh Midom Capabilities in the plugin.

MP3 is not available:

- Verify WanGP can find ffmpeg.
- Verify ffmpeg includes `libmp3lame`.
- If MP3 transcoding is unavailable, the worker should report WAV-only output for affected models.

HTTP URL is rejected:

- Use HTTPS for normal deployments.
- For local development only, enable the matching localhost or private LAN / tailnet HTTP checkbox.
- Make sure the host resolves to localhost or a private LAN/tailnet address.

Pairing succeeds but an old worker reports 401/403:

- The old pairing was probably revoked or expired in Midom.
- The plugin removes stale non-active pairings automatically when Midom rejects them.
- Generate a fresh pairing code if the current project pairing was revoked.

Jobs queue but do not start quickly:

- Check whether the worker is running.
- Check whether the worker is in long-idle standby and needs Wake Worker.
- Check whether another paired project already owns the active local WanGP generation.
- Check whether the pairing was created with the job family enabled. Midom may offer separate pairing choices for AI Media Generation, Event Video Processing, and Storyboard FFmpeg processing.

Storyboard FFmpeg jobs run hosted instead of on the worker:

- Restart WanGP after updating the plugin so the new capability report is loaded.
- Create a fresh pairing if Midom still shows old capabilities for the worker.
- Confirm the pairing allows the relevant local processing job type.
- Confirm the plugin log reports `storyboard_ffmpeg_processor` capabilities.
- Confirm the specific operation type is advertised by the worker and allowed by Midom.

Storyboard matte overlays render as normal rectangles:

- Confirm the job includes an `overlay_image` input with a matte/mask role, or a `processing.operation_payload.mask_dbfileid` / `mask_input_id` value matching the downloaded matte input.
- Confirm the plugin log says `matte_detected=True` and `final_overlay_mode=luminance_matte`.
- If a matte is provided but cannot be applied, the plugin should fail the job clearly instead of silently rendering an unmasked rectangle.

## Security Notes

This plugin stores scoped worker credentials, not a user's normal Midom login credentials.

The worker token should only be able to:

- Register/update worker capabilities.
- Send heartbeats.
- Poll and claim assigned media jobs.
- Download inputs for claimed jobs.
- Report progress.
- Upload generated artifacts for claimed jobs.
- Complete, fail, disconnect, or respond to revocation for its own worker scope.

Midom must treat the plugin as an untrusted client. A modified plugin can lie about capabilities, progress, output metadata, and version. Server-side Midom validation remains authoritative.

Report suspected vulnerabilities privately according to [SECURITY.md](SECURITY.md). Do not post pairing codes, worker tokens, private project files, or full unreviewed logs in public issues.

This plugin is released under the MIT License. WanGP, model files, LoRAs, FFmpeg, Python packages, and other third-party dependencies remain governed by their own licenses.

Detailed Midom-side synchronization notes, internal threat-model checklists, and future planning documents are not published in this public plugin repository. Public releases should document the operator-facing behavior here and keep server-side hardening details in Midom's private engineering documentation.

## Development Notes

This plugin is a separate Git repository nested under:

```text
Wan2GP/plugins/Midom-at-AWS-worker-bridge/
```

Useful local checks:

```bash
python -m py_compile plugin.py
python -m pytest -q tests
git diff --check
```

Native-source integration tests, including the ACE XL route and v18 resolution validators, use the actual WanGP source. A plugin installed under `Wan2GP/plugins/` finds it automatically. For a standalone repository checkout, set `WAN2GP_ROOT` to the WanGP installation directory before running tests. Native integration checks are skipped when the required source is unavailable; other plugin tests still run.

For the complete public-checkout run:

```bash
WAN2GP_ROOT=/path/to/Wan2GP python -m pytest -q tests
```

An optional SenseNova metadata-envelope cross-check also reads the Midom
source. Set `MIDOM_SOURCE_ROOT=/path/to/Midom` to enable it; otherwise that
one check is skipped and the independent fixture/runtime checks still run.

The separate offline ACE tokenizer check uses the synthetic pinned vectors in
`tests/fixtures/music_song_v1_tokenizer_evidence_draft.json`. With Transformers
and the pinned tokenizer files available, run:

```bash
WAN2GP_ROOT=/path/to/Wan2GP python tests/verify_ace_xl_tokenizer_vectors.py /path/to/ace/tokenizer
```

It validates only the four ACE XL vectors; the historical MiniMax evidence in
that fixture does not advertise or implement MiniMax Music 3. Neither command
downloads weights, runs GPU inference, or establishes song quality.

The optional worker-panel browser checks use real Gradio 5.29.0 and Playwright/Chromium in an isolated test environment. Run them separately with `MIDOM_RUN_WORKER_PANEL_BROWSER=1 python -m pytest -q tests/test_worker_panel_browser.py`. They test the production panel's desktop/mobile layout and callbacks with simulated pairing and worker execution; they do not contact Midom or run inference. The ordinary suite skips these two browser cases. Set `MIDOM_PANEL_SCREENSHOTS` to retain their screenshots in a chosen directory.

Do not commit local `worker_config.json`, generated media, pairing codes, bearer tokens, or OS sidecar files.

Private development checkouts may contain an ignored `internal-docs/` directory for Midom-side synchronization notes and planning records. Those files are intentionally excluded from the public plugin repository.
