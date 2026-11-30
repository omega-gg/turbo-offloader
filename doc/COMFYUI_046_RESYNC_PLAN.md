# Re-sync turbo-offloader and turboCLI with ComfyUI v0.46.4

## Context

turbo-offloader vendors ComfyUI v0.45.4 (`offloader/comfy/`), mirrors pieces of it by cited
lines (`offloader/*.py`), and turboCLI's reference install (`test/comfyui.sh`) is the same tag,
so turbo and ComfyUI are compared on the same code. ComfyUI is at v0.46.4 (`4fcb662`, 85 commits
since). The flux3 plan already read v0.46.3 and expected "a routine re-sync, no parity risk".
This is that re-sync, following `turbo-offloader/resync.md`. The plan is copied to
`turbo-offloader/doc/COMFYUI_046_RESYNC_PLAN.md`, beside the v0.39 one.

## What changed upstream (read from GitHub, v0.45.4...v0.46.4)

- **Pins unchanged**: comfy-aimdo 0.6.0, comfy-kitchen 0.2.41, torch unpinned. So turboCLI's
  `bash/turbo/build.sh` keeps its versions (its offloader pin is bumped by the user).
- **Vendored, changed (7 files, copied verbatim)**: `cli_args.py` (`--directml` gone,
  `--force-output-rerun`), `model_management.py` (DirectML and `lowvram_available` removed,
  `cuda_version_warning`), `model_patcher.py` (buffer backups keep their owner, #16491),
  `ops.py` (`cast_bias_weight` takes the input's dtype for a quantized input too),
  `sd1_clip.py` (a tokenizer embedded in a file's metadata), `text_encoders/llama.py` (Ovis),
  `text_encoders/qwen35.py` (pad and image tokens read off the vocabulary, `te(vocab_size,
  tokenizer_json)`). No new file joins the copy, no new `comfy_aimdo.X` import, the two
  comment-outs (`lora.py`, `hooks.py`) are in files that did not change.
- **Qwen3.5 checked**: the ids the tokenizer now reads are the old constants (`<|endoftext|>`
  248044, `<|image_pad|>` 248056, `<|video_pad|>` 248057 in `qwen35_tokenizer/`), and
  `Qwen35Config.stop_tokens[0]` is 248044: MOSS-Image's encode is unchanged. Its sd.py branch
  (`moss_image.te`) did not change.
- **Mirrored files, changed**: `sd.py`, `model_base.py`, `model_detection.py`,
  `supported_models.py`, `model_management.py`, `main.py`, `nodes.py`. The changes are SenseNova,
  PAN 2, checkpoint conversion and DirectML: none touches what the offloader mirrors, except:
  - sd.py's text encoder loader now passes a file's `*_tokenizer_json` metadata as
    `tokenizer_data` (and the generic Qwen3.5 branch passes `vocab_size`). `adapter.CLIP` passes
    `tokenizer_data={}`. Not mirrored: none of the engines' text encoder files carries that
    metadata (checked by reading their safetensors headers, a range request each). One line in
    resync.md says so.
  - the lines move: every citation into those files is re-pointed (below).
- **Unchanged**: `samplers.py`, `k_diffusion/`, `model_sampling.py`, `lora.py`, every `ldm/` and
  `text_encoders/` file the engines run besides the two above, the mirrored `comfy_extras` nodes
  (the `nodes_qwen.py` that changed is the API node), and `VideoFromComponents.save_to` with the
  helpers `runner/video.py` mirrors (only moved).

## Steps

### turbo-offloader

1. Shallow-clone v0.45.4 and v0.46.4 into the scratchpad. Copy the 7 files from v0.46.4 over
   `offloader/comfy/`, then diff the whole vendored tree against v0.46.4: only the two
   comment-outs and `__init__.py` may differ.
2. Smoke test, resync.md step 4 (both commands, with and without the comfy_aimdo stand-ins).
3. Re-point the citations. A one-off scratchpad script maps v0.45.4 lines to v0.46.4 for the 5
   changed mirrored files (`difflib` opcodes), finds every `<file>.py:N-M` (and its `:N-M`
   continuations) in `offloader/*.py`, `resync.md` and `implementation.md`, prints old → new and
   flags a range that crosses a changed hunk. The unflagged ones are rewritten by the script, the
   flagged ones read and fixed by hand. `(v0.45.4)` becomes `(v0.46.4)` in the same comments.
4. Pins: the ComfyUI commit and tag in `resync.md`, `README.md`, `offloader/comfy/__init__.py`
   and `dummy.md`'s diagram.
5. `implementation.md`: a "v0.46 re-sync" bullet after the v0.45 one (files changed, nothing to
   port, the tokenizer metadata not mirrored, the check results).

### turboCLI

6. `test/comfyui.sh`: `comfyui="v0.46.4"` (the Modal image rebuilds on its own).
7. `runner/engine/comfy_minimax_h3.py:284`: `model_base.py:2240-2252` re-pointed;
   `runner/video.py`: `v0.46.4`, the helpers' range (283-396, the new conform helpers follow).
   turboCLI's `implementation.md` names no ComfyUI version; the historical plan docs under
   `doc/` keep their v0.45.4.

## Verification

Cheapest first, one targeted run each (Modal costs):

1. Local, free: step 1's tree diff, step 2's smoke test, `python -m py_compile` on every edited
   `.py`, the citation script's report empty of unresolved entries.
2. Modal, the working trees uploaded (`test/modal.sh`), L40S, 1024, no repeat:
   `modal.sh run --comfy /opt/ComfyUI comfy-flux2-4b comfy-moss-image`. turbo's images must be
   `SAME` as `test/reference/cuda-NVIDIA-L40S-1024.txt` (the patcher, ops and the Qwen3.5
   tokenizer paths), and ComfyUI v0.46.4's against v0.45.4's recorded md5 says whether upstream
   moved numerics. A changed image is investigated before anything else runs.
3. Only if 2 passes: `modal.sh run --big --comfy /opt/ComfyUI comfy-minimax-h3-image`, the
   engine where a mirror off by a rounding shows first (resync.md step 6).

Nothing is committed or pushed until asked; the turboCLI offloader pin is the user's.
