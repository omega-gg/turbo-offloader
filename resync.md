# Re-syncing the vendored ComfyUI snapshot

`offloader/comfy/` is a **byte-for-byte snapshot** of ComfyUI's offloading subsystem, driven
through `offloader/adapter.py` so turboCLI's diffusers pipelines reuse ComfyUI's device-agnostic
(CPU/CUDA/MPS) partial-offload path with 1:1 parity. What the offloader takes from ComfyUI falls in
three categories, and each one has its own step in a re-sync:

1. **Copied verbatim**: re-copy the files from the new tag.
2. **Edited**: two one-line comment-outs, re-applied after the copy.
3. **Mirrored or called by name, not copied**: code in `offloader/` that reproduces a piece of
   ComfyUI or depends on one of its internals, each citing its upstream lines; diff those lines
   between the two tags and port any change.

Nothing else should differ from upstream.

## Source snapshots (bump together)

Pin tagged releases only, never a branch head: copy from the ComfyUI tag, and take comfy-aimdo /
comfy-kitchen at the versions that tag's `requirements.txt` pins.

| repo          | commit                                     | tag                    |
|---------------|--------------------------------------------|------------------------|
| ComfyUI       | `908b255d84823bcd8449ce149bdd1ef3706a6490` | v0.50.0                |
| comfy-aimdo   | `8d6077b58333d651ea46cef4ab880a8adb7ac9ce` | v0.6.2 (pip)           |
| comfy-kitchen | `ad95d1c60679cc449d42258892885935eef7d591` | v0.2.45 (pip)          |

The runtime matches the reference ComfyUI install too, so turbo and ComfyUI are compared on the
same kernels: torch 2.14.1+cu130, torchvision 0.29.1, torchaudio 2.11.0 (pinned in turboCLI
`bash/turbo/build.sh`).

## 1. Copied verbatim from `ComfyUI/comfy/`

Flat modules: `model_management.py`, `model_patcher.py`, `ops.py`, `memory_management.py`,
`utils.py`, `lora.py`, `float.py`, `quant_ops.py`, `patcher_extension.py`, `hooks.py`,
`pinned_memory.py`, `model_prefetch.py`, `cli_args.py`, `options.py`, `system_memory.py`,
`internal_logging.py`, `rmsnorm.py`, `storage.py` (these four are imported by the others since
v0.39; none pulls anything off-path), `configurable.py` (imported by `model_patcher.py` since
v0.41), `anonymous_file.py` (imported by `utils.py` since v0.45, standard library only),
`model_state.py` (since v0.50: imported by `model_patcher.py` and the text encoders, and what
Qwen-Image 2.1's prefix cache loads through), `latent_formats.py` with the `nested_tensor.py` it
imports (Ideogram 4.6's latent statistics, the previews' color factors).

Packages (whole dir): `comfy_types/`, `weight_adapter/`.

Model code, for the VAEs an engine runs as ComfyUI's own (`comfy_vae`, category 3):
`ldm/wan/vae.py` (Wan 2.1: Qwen-Image, Krea 2), `ldm/wan/vae2_2.py` (Wan 2.2 layout: Qwen-Image
2.1), `ldm/models/autoencoder.py` (the FLUX.2 VAE: MOSS-Image), `ldm/minimax/vae.py` (the
MiniMax-H3-Image and H3 video VAEs), `ldm/minimax/audio_vae.py` (the H3 audio VAE, its
reference audio resampled by `audio.py`),
`ldm/seedvr/vae.py` (the SeedVR2 VAE), and what they import,
`ldm/modules/diffusionmodules/model.py` (with that package's empty `__init__.py`),
`ldm/modules/distributions/` (whole dir), `ldm/modules/ema.py`; and `diffusers_convert.py`, which
sd.py runs on a VAE file in diffusers' layout.

Model code, for the transformers an engine runs as ComfyUI's own (category 3):
`ldm/qwen_image/model.py` (Qwen-Image, Qwen-Image-Edit), `ldm/qwen_image21/model.py` (Qwen-Image
2.1), `ldm/flux/model.py` (FLUX.2), `ldm/flux3/model.py` (FLUX.3),
`ldm/ideogram4/model.py` (Ideogram 4.6), `ldm/krea2/model.py` (Krea 2),
`ldm/lumina/model.py` (Z-Image), `ldm/moss_image/model.py` (MOSS-Image), `ldm/minimax/model.py`
(the H3 DiT: MiniMax-H3-Image, and MiniMax H3's audio-video model), `ldm/seedvr/model.py`
(SeedVR2's NaDiT, with its
`attention.py` and `constants.py`), and what they import when they load: `ldm/flux/layers.py`, `ldm/flux/math.py`, `ldm/lightricks/model.py`,
`ldm/lightricks/symmetric_patchifier.py`, `ldm/modules/attention.py`,
`ldm/modules/torus.py`, `ldm/modules/sub_quadratic_attention.py`,
`ldm/modules/diffusionmodules/util.py`, `ldm/modules/diffusionmodules/mmdit.py`,
`ldm/chroma_radiance/layers.py`, `ldm/util.py`, `ldm/common_dit.py`, `ldm/wan/model.py`,
`ldm/wan/model_animate2.py`. Imports made inside a function are left out: they only run on paths
the offloader never takes.

Model code, for the text encoders an engine runs as ComfyUI's own (category 3):
`text_encoders/qwen_image.py` (Qwen2.5-VL-7B), `text_encoders/qwen_image21.py` (Qwen3-VL-8B),
`text_encoders/flux.py` (FLUX.2's Qwen3 4B and 8B, FLUX.3's Qwen3-VL-4B),
`text_encoders/ideogram4.py` (Ideogram 4.6's Qwen3-VL-8B), `text_encoders/krea2.py` (Krea 2's
Qwen3-VL-4B), `text_encoders/z_image.py` (Qwen3 4B), `text_encoders/moss_image.py`
(MOSS-Image's Qwen3.5 9B), `text_encoders/minimax.py` (H3's Qwen3-VL 32B), and what they import
when they load: `text_encoders/qwen3vl.py`,
`text_encoders/qwen35.py`, `text_encoders/qwen_vl.py`, `text_encoders/llama.py`,
`text_encoders/sd3_clip.py`, `text_encoders/t5.py`, `text_encoders/bpe_tokenizer.py`,
`text_encoders/tokenizer.py`, `text_encoders/token_stream.py`, `text_encoders/dflash.py`,
`sd1_clip.py`, `sdxl_clip.py`, `clip_model.py`, with the tokenizer files they read,
`text_encoders/qwen25_tokenizer/` and `text_encoders/qwen35_tokenizer/` (data, byte-for-byte).

`cli_args.py` + `options.py` are vendored as-is (not stubbed): `options.args_parsing` is `False`, so
`cli_args` does `parser.parse_args([])` and every flag gets its upstream default. This is more
faithful and lower-maintenance than a hand-written `args` stub (no field list to drift).

## 2. Edited: two one-line comment-outs

Each is a single commented import for a dependency that is **off the offloader's code path**, so
the offloader is unaffected; only unrelated helper functions would `NameError` if ever called (they
are not). Grep `# [turbo-offloader] disabled for turboCLI:` to find them all.

| file      | line   | commented import                              | why it's off-path |
|-----------|--------|-----------------------------------------------|-------------------|
| `lora.py` | ~22    | `import comfy.model_base`                     | only used by `model_lora_keys_unet()` (LoRA key-mapping at load time), which the adapter bypasses; would otherwise pull the whole model zoo |
| `hooks.py`| ~17    | `from node_helpers import conditioning_set_values` | only used by the conditioning helpers at the bottom of the file (~L692-781); keeps every hook class/enum `ModelPatcher` needs verbatim |

## 3. Mirrored or called by name, not copied

Code in `offloader/` that reproduces a piece of ComfyUI, or relies on one of its internals by name.
The verbatim copy does not cover it, so a re-sync diffs the upstream lines listed here.

### ComfyUI's VAE, from `comfy/sd.py`

`sd.py` imports most of ComfyUI (every model, every text encoder), so it is not vendored: a
`comfy.sd` import would cost a cold start about 0.8 s and about 100 MB of RAM. What `comfy_vae`
needs from it is copied into `offloader/adapter.py`, each piece citing its `sd.py` lines (v0.50.0):

| upstream | in adapter.py | what |
|---|---|---|
| `VAE.__init__` branches, sd.py:878-919, :710-748 on the defaults of :509-519 | `_comfy_vae_model` | the model a file gets and its settings: Wan 2.1 (:872-887), Qwen-Image 2.1 (:849-859), the FLUX.2 VAE (:678-716, its small decoder too), the MiniMax-H3-Image VAE (:1050-1124, its image branch: the release's latent statistics, `handles_tiling`, its memory estimates), the SeedVR2 VAE (:609-624: `disable_offload`, `handles_tiling`, `format_encoded`, its own estimates) |
| sd.py:1082-1157 (the stock decoder: int8 through `mixed_precision_ops`, `h3_t1_direct` off the metadata, LightVAE's kept blocks), :1127-1147 | `_comfy_vae_model` | MiniMax H3's video and audio VAEs and their settings: ratios, `handles_tiling`, identity `process_output`, the memory estimates; the Sol and noncausal decoders are not mirrored |
| sd.py:522-524; end of `VAE.__init__`, sd.py:1198-1220; `VAELoader.load_vae`, nodes.py:845-862 | `ComfyVAE._build` | the file read with its metadata (a diffusers layout converted), device, dtype, the patcher, the weight load (not strict, missing keys printed) |
| `VAE.decode`, sd.py:1409-1460; `VAE.encode`, sd.py:1564-1621 | `ComfyVAE.decode` / `encode` | `load_models_gpu` with the estimate, the out-of-memory fallback, `format_encoded` on the float32 output (`vae_output_dtype`); unlike sd.py, `encode` returns the caller's dtype, as the pipeline feeds it to its transformer |
| the output pre-allocated for `comfy_has_chunked_io`, sd.py:1434-1444; `process_output` | `ComfyVAE.decode`, `process_output` | a chunked decoder writes into the output on the intermediate device; the output clamped to [-1, 1] for a diffusers pipeline unless the model declares its identity |
| `decode_tiled_`, `decode_tiled_3d` (sized at sd.py:1475-1498), `encode_tiled_`, `encode_tiled_3d` | the same names on `ComfyVAE` | the tiled fallbacks |
| the tiles of `_decode_tiled_owned`, sd.py:1474-1485; of `_encode_tiled_owned`, sd.py:1607-1611 | `ComfyVAE._decode_tiled_owned`, `encode` | the fallback of a VAE that tiles itself (`handles_tiling`) |
| main.py:326-327 | `enable_vbar` | `CoreModelPatcher` becomes `ModelPatcherDynamic` |

Adding a VAE: vendor its `comfy/ldm/` model file and what it imports (category 1), add its `sd.py`
branch to `_comfy_vae_model`, then compare a decode against ComfyUI's on the same latent.

### ComfyUI's transformers, behind a diffusers pipeline's call

An engine can name its transformer by ComfyUI's model (`load_pipe_comfy`'s `transformer["model"]`):
the offloader then builds ComfyUI's own model from its file and runs it behind the call the
diffusers pipeline makes, so its fused kernels, per-block prefetch and caches come with each
re-sync. Each model has an adapter in `offloader/` (`_comfy_model` picks it); what ComfyUI keeps
around the model is mirrored there (v0.50.0):

| upstream | in offloader/ | what |
|---|---|---|
| `load_diffusion_model_state_dict`, sd.py:2544-2639; model_base.py:192-205 | `adapter.load_comfy_single_file` | the file read, its quantization, ComfyUI's ops for the storage and compute dtypes (sd.py:2613-2622), the build, its dtypes archived (model_base.py:205: the patcher loads a file's tensor in its layer's dtype) and the weight load, assigned under a dynamic patcher (sd.py:2635), or when the file is in the model's dtype (`adapter.lazy_layers`: the layers built without weights, ops.py:618-657, as under aimdo) |
| `BaseModel`, model_base.py:182-284 (`_apply_model`'s options, :254-257); `model_lora_keys_unet`'s generic entries, lora.py:200-207 | `adapter.BaseModel` | what every model shares: what the patcher and the pipeline read off it (a `cache_context` that keeps nothing), its LoRA keys |
| `count_blocks`, model_detection.py:9-20 | `adapter.count_blocks` | how many blocks a prefix numbers, for each model's `detect` |
| the grids `process_img` builds per image (e.g. ldm/flux/model.py, ldm/flux3/model.py) | `adapter.id_grids` | each grid's size off a pipeline's position ids, read once per run |
| model_detection.py:1018-1027 | `qwen_image.detect` | Qwen-Image's settings off its file (2511's `index_timestep_zero`) |
| `model_base.QwenImage`, model_base.py:2770-2801; `BaseModel._apply_model`, model_base.py:229-271 | `qwen_image.QwenImage` | the model ComfyUI samples, its references as `edit` hands them |
| `TextEncodeQwenImageEditPlus`, nodes_qwen.py:75-109 | `qwen_image.QwenImage.edit`, `qwen_image._scale` | each reference at about 1024x1024 on the 8 grid, VAE-encoded before sampling |
| `model_lora_keys_unet`, lora.py:337-350 | `qwen_image.QwenImage.lora_keys` | its names, a fused `gate_up` (Qwen-Image 2.1's) by its two halves |
| model_detection.py:997-1016 | `qwen_image21.detect` | Qwen-Image 2.1's settings off its file |
| `model_base.QwenImage21`, model_base.py:2811-2865; `BaseModel._apply_model`, model_base.py:229-271 | `qwen_image21.QwenImage21`, over `qwen_image.QwenImage` | the model ComfyUI samples: dynamic units, `current_patcher`, the writable prefix cache, the casts around the transformer |
| the writable model `CFGGuider.outer_sample` opens before sampling, samplers.py:1248-1254 | `qwen_image21.QwenImage21._get_writable` | opened on a run's first forward, once its conditioning is known, released by the node's teardown |
| `TEModel.encode_token_weights`, text_encoders/qwen_image21.py:62-76 | `qwen_image21.QwenImage21.forward` | the vision tokens leave the text, a slot recording where each image goes |
| model_detection.py:273-329, :359-362 | `flux2.detect` | FLUX.2's settings off its file |
| `Flux.process_unet_state_dict`, supported_models.py:758-765 | `flux2.process` | the QK norms' scales as weights (FLUX.2 and FLUX.3) |
| `model_base.Flux2` and `Flux`, model_base.py:1008-1138; `BaseModel._apply_model`, model_base.py:229-271 | `flux2.Flux2` | the model ComfyUI samples: the text left-padded to 512, guidance 3.5, the references by index |
| `model_lora_keys_unet`, lora.py:276-290 | `flux2.Flux2.lora_keys` | its diffusers names, the fused `linear1`'s qkv |
| model_detection.py:263-272 | `flux3.detect` | FLUX.3's settings off its file |
| `model_base.Flux3`, model_base.py:1141-1171; `BaseModel._apply_model`, model_base.py:229-271 | `flux3.Flux3` | the model ComfyUI samples; a flow map's step target as `sample_sigmas`, and its text and references run every step (:1141) |
| `model_lora_keys_unet`, lora.py:352-358 | `flux3.Flux3.lora_keys` | the fused qkv by its three projections |
| model_detection.py:1030-1037 | `ideogram4.detect` | Ideogram 4.6's settings off its file |
| `model_base.Ideogram4`, model_base.py:2889-2913; `Ideogram46`, supported_models.py:2051-2057; `BaseModel._apply_model`, model_base.py:229-271 | `ideogram4.Ideogram4` | the model ComfyUI samples, each grid off the pipeline's position ids; `Ideogram46`'s latent format, which the engine reads |
| `Ideogram4Transformer2DModel._ref_to_tokens`, ldm/ideogram4/model.py:294-300 | `ideogram4.Ideogram4.forward` | undone: the pipeline's reference tokens back to latents |
| model_detection.py:1086-1099 | `krea2.detect` | Krea 2's settings off its file |
| `model_base.Krea2`, model_base.py:2915-2945; `BaseModel._apply_model`, model_base.py:229-271 | `krea2.Krea2` | the model ComfyUI samples, the target's grid off the pipeline's position ids |
| `model_lora_keys_unet`, lora.py:373-382 | `krea2.Krea2.lora_keys` | the diffusers names of each weight (`krea2_to_diffusers`) |
| model_detection.py:594-604, :616-640 | `lumina2.detect` | Z-Image's settings off its file |
| `model_base.Lumina2`, model_base.py:1584-1637; `BaseModel._apply_model`, model_base.py:229-271 | `lumina2.Lumina2` | the model ComfyUI samples: the text's length as `num_tokens`, conds of different lengths apart |
| `model_lora_keys_unet`, lora.py:384-393 | `lumina2.Lumina2.lora_keys` | its diffusers names (`z_image_to_diffusers`) |
| model_detection.py:1058-1066; `MOSSImage.process_unet_state_dict`, supported_models.py:2108-2110 | `moss_image.detect`, `moss_image._process` | MOSS-Image's settings off its file, `rope.bands` dropped |
| `model_base.MOSSImage`, model_base.py:2947-2976; `BaseModel._apply_model`, model_base.py:229-271 | `moss_image.MOSSImage` | the model ComfyUI samples: the uncond's skipped blocks as `SkipLayerGuidanceDiTSimple` replaces them (nodes_slg.py:116-151), the references' keys and values computed once |
| `TextEncodeMOSSImageEdit` (Moss-Image-Edit), nodes_moss_image.py:95-149; `ImageScaleToTotalPixels`, nodes_post_processing.py:254-263 | `moss_image.MOSSImage.edit`, `_scale`, `_encode` | the source at about 1 MP on the 16 grid, encoded by ComfyUI's VAE (`comfy_vae`) |
| `MOSSImage.extra_conds`' `ref_kv`, model_base.py:2966-2974 | `moss_image.MOSSImage.extra_conds` | the references' keys and values once, before sampling |
| `model_lora_keys_unet`, lora.py:361-371 | `moss_image.MOSSImage.lora_keys` | bare module paths, a fused qkv by its three projections |
| model_detection.py:401-434 (the image branch, the `config` metadata; Comfy-Org's file is the curve form, an `adaln_t_table`) | `minimax_h3_image.detect`, `_config` | MiniMax-H3-Image's settings off its file, the PDD heads' count and grid off its header |
| `MiniMaxH3ImageModelSampling`, ldm/minimax/sampling.py:7-32 | `minimax_h3_image.sampling` | the sigma `FlowSampler` runs on: linear in the PDD grid's index |
| `model_base.MiniMaxH3Image` and `MiniMaxH3.extra_conds`, model_base.py:2292-2346, :2480-2492; `BaseModel._apply_model`, model_base.py:229-271 | `minimax_h3_image.MiniMaxH3Image` | the model ComfyUI samples: the text refined once, the payload (token tags, references, the KSampler's seed, the packed layout), the sampler's sigmas for the PDD heads |
| `MiniMaxH3ImageConditioning`, nodes_minimax_h3.py:702-776; `ResizeImageMaskNode`'s scale_total_pixels and scale_to_multiple_cover, nodes_post_processing.py:362-433 | `minimax_h3_image.MiniMaxH3Image.edit`, `extra_conds`, `_source`, `_short_edge` | the edit template's source, sized once (4 MP, then the 32 grid, by area) for both copies, at a 1024 to 2048 short edge for ComfyUI's VAE, encoded after the text encoder (the VAE sizes its tiles to the free VRAM) |
| `model_lora_keys_unet`, lora.py:425-434 | `minimax_h3_image.lora_keys` (both H3 adapters') | bare module paths, a single-head LoRA on head 0 of each PDD bank (video, and audio where there is one) |
| model_detection.py:401-434 (the audio branch: `audio_latents_dim`) | `minimax_h3.detect` | MiniMax H3's settings off its file, over the image branch's |
| `MiniMaxH3` sampling settings, supported_models.py:988-1014; `ModelSamplingAV`, model_sampling.py:300-368 | `minimax_h3.sampling`, `minimax_h3.MiniMaxH3.audio_scale`, `memory_usage_factor` | flow at shift 12 with the default ×1000 multiplier, the audio carried at 12 / 3 |
| `model_base.MiniMaxH3`, model_base.py:2228-2309; `BaseModel._apply_model`, model_base.py:229-271; `pack_latents` / `unpack_latents`, utils.py:1445-1465; `CFGGuider.sample`'s pack, samplers.py:1298-1301 | `minimax_h3.MiniMaxH3` | the model ComfyUI samples on the flat pack of the video and audio latents: the payload (token tags, keyframes and their latents, seed, audio scale, packed layout), the audio scaled in and out |
| `MiniMaxH3ReferenceToVideo`, `MiniMaxH3AddGuide`, `_encode_ref_audio`, `adapt_canvas`, nodes_minimax_h3.py:68-96, :183-410; `vae_encode_crop_pixels` for the audio VAE, sd.py:1278-1300; LoadVideo (`VideoFromFile.get_components`) | `minimax_h3.MiniMaxH3.reference_to_video`, `add_guide`, `_encode_audio`, `_canvas`, `_soundtrack`; `adapter.load_video` | the references (pictures to the output's area on the 32 grid, videos on the 768 canvas cut to the output's frames on the 17k+5 grid with their own soundtrack, audio resampled to 32 kHz, cut to whole latent frames, stereo) and the guides (a frame center-cropped, an audio cut to what is left of the soundtrack) |
| `MiniMaxH3.extra_conds`' refs, model_base.py:2292-2346 | `minimax_h3.MiniMaxH3.extra_conds` | `refs`, the references' video and audio latents after the keyframes', the layout with them |
| model_detection.py:714-750 | `seedvr2.detect` | SeedVR2's settings off its file: the 7B with separate or shared MM blocks, or the 3B |
| `SeedVR2` sampling settings, supported_models.py:1883-1915; `ModelSamplingDiscreteFlow`, model_sampling.py:305-317 | `seedvr2.sampling`, `seedvr2.SeedVR2.memory_usage_factor` | flow at shift 1 and the default ×1000 multiplier; BASE's memory_usage_factor 2.0 |
| `model_base.SeedVR2`, model_base.py:978-987; `BaseModel._apply_model`, model_base.py:229-271; `SeedVR2Conditioning`, nodes_seedvr.py:395-414 | `seedvr2.SeedVR2` | the model ComfyUI samples: the 17-channel `condition`, the stored positive conditioning as the context at cfg 1 (one branch) |

### ComfyUI's sampler, behind a pipeline's scheduler

An engine whose template samples otherwise than diffusers' schedulers do can take ComfyUI's
KSampler instead (`comfy_sampler`): `adapter.FlowSampler` answers the scheduler calls a pipeline
makes (`set_timesteps`, `timesteps`, `sigmas`, `step`), for a flow model. `samplers.py` and
`k_diffusion/` are not vendored (they import most of ComfyUI); what it needs is mirrored (v0.50.0),
and checked against them bit for bit:

| upstream | in adapter.py | what |
|---|---|---|
| `ModelSamplingDiscreteFlow`, model_sampling.py:300-347 | `FlowSampler._table`, `_sigma`, `percent_to_sigma` | the shifted sigma table, or the table of a model's own sigma (`sigma=`, a model sampling such as MiniMax-H3-Image's) |
| `simple_scheduler`, `normal_scheduler`, samplers.py:656-704; the sigmas on the device, samplers.py:1274 | `FlowSampler._schedule`, `set_timesteps` | the schedules |
| `calculate_denoised` (CONST), model_sampling.py:35-37 | `FlowSampler.step` | the denoised off the model's velocity |
| `sample_euler`, k_diffusion/sampling.py:190-212 | `FlowSampler.step` | one Euler step |
| `sample_res_multistep` (`res_multistep` at eta 0), k_diffusion/sampling.py:1462-1529 | `FlowSampler._res_multistep` | one res_multistep step: Euler first and onto sigma 0, then the second order step on the previous denoised |
| `beta_scheduler`, samplers.py:707-719 | `FlowSampler._schedule` | the beta schedule (alpha = beta = 0.6, scipy's ppf) |
| `sample_er_sde`, k_diffusion/sampling.py:1593-1656; `offset_first_sigma_for_snr`, :168-176; `default_noise_sampler`, :78-88 | `FlowSampler._er_sde`, `_noise` | one ER-SDE step, its noise drawn from the KSampler's seed |

### ComfyUI's quick preview

| upstream | here | what |
|---|---|---|
| `Latent2RGBPreviewer`, `preview_to_image`, latent_preview.py:17-28, :60-83 | `preview` (`offloader/__init__.py`) | the color factors and bias of a latent format, to 8 bits; FLUX.2's `latent_rgb_factors_reshape` is its 2x2 patch unfolding |

### ComfyUI's text encoders, behind a diffusers pipeline's encode

An engine can name its text encoder by ComfyUI's model too (`text_encoder["model"]`): the
offloader loads it as `CLIPLoader` does, and the pipeline encodes through it, as `CLIPTextEncode`
does. sd.py is not vendored (see above), so what it does for a text encoder is mirrored:

| upstream | in offloader/ | what |
|---|---|---|
| `CLIP`, sd.py:252-317, :340-351, :416-447, :449-463, :479-484 | `adapter.CLIP` | the tokenizer, the model behind its patcher, the encode; a file in the model's dtype assigned too, as `load_comfy_single_file` does |
| `llama_detect`, text_encoders/hunyuan_video.py:11-23 (sd.py:1942-1950 picks the file) | `adapter.llama_detect` | a Llama-family encoder's dtype and quantization |
| `LoadImage`, nodes.py:1782-1789 | `adapter.load_image` | a PIL image as an IMAGE |
| `load_text_encoder_state_dicts`, sd.py:1957-1967 | `adapter.load_clip_sd`, `adapter.qwen3vl_sd` | the file's renames, a Qwen3-VL file's prefixes |
| the krea2 branch, sd.py:2166-2169 | `krea2.TextEncoder` | Krea 2's model and tokenizer |
| the qwen_image branch, sd.py:2100-2109; `TextEncodeQwenImageEditPlus`, nodes_qwen.py:75-109 | `qwen_image.TextEncoder` | Qwen-Image's, the prompt with each image at about 384x384 |
| sd.py:2190-2193; `TextEncodeQwenImage21`, nodes_qwen.py:144-180 | `qwen_image21.TextEncoder` | Qwen-Image 2.1's, the prompt with its images |
| sd.py:1909-1918, :2123-2139 | `flux2.TextEncoder` | FLUX.2's, Qwen3 4B or 8B by its width |
| sd.py:2170-2173 | `flux3.TextEncoder` | FLUX.3's Qwen3-VL-4B |
| sd.py:2158-2161 | `ideogram4.TextEncoder` | Ideogram 4.6's Qwen3-VL-8B |
| sd.py:2123-2129 | `lumina2.TextEncoder` | Z-Image's Qwen3 4B |
| sd.py:2143-2147 | `moss_image.TextEncoder` | MOSS-Image's Qwen3.5 9B |
| sd.py:1906-1908, :2208-2210; `MiniMaxH3ImageConditioning`, nodes_minimax_h3.py:765-768 | `minimax_h3_image.TextEncoder` | H3's Qwen3-VL 32B, the prompt after each picture labeled "Picture n: ", seen at a 1024 short edge, and its token tags |
| `MiniMaxH3ImageToVideo`'s encode, nodes_minimax_h3.py:173-174 | `minimax_h3.TextEncoder` | the keyframes as the node sizes them, labeled "<Picture n>: " (the tokenizer's default) |
| `MiniMaxH3ReferenceToVideo`'s encode, nodes_minimax_h3.py:375 | `minimax_h3.TextEncoder` (`items`) | the references presented as `<Picture i>` / `<Video k>` / `<Audio j>` (`minimax_ref_items`), a video at 2 fps |
| `LoadAudio`'s load, nodes_audio.py:360-396, :398-430 | `adapter.load_audio` | an audio file decoded with PyAV to float32 PCM |
| `text_encoder_dtype`'s flags (`--bf16-text-enc` and kin), model_management.py:1260-1275 | `adapter.CLIP`'s `dtype`, a text encoder spec's `"dtype"` (`load_pipe_comfy`) | one encoder in the dtype a flag would set for all |
| `--disable-pinned-memory`, cli_args.py:207, read at model_management.py:1698-1711 | `adapter`'s import (`OFFLOADER_DISABLE_PINNED_MEMORY=1`) | no pinned host copy of the weights, the flag set before model_management imports |
| `SDPA_BACKEND_PRIORITY`, ops.py:70-75, as the experimental H3's cudnn_attention.py node reorders it | `adapter.BaseModel.attention` (every model adapter) | cuDNN ahead of flash for one generation (turboCLI's `attention=cudnn`), restored after |

Not mirrored: a tokenizer embedded in a file's metadata, which `load_clip` hands the encoder as
`tokenizer_data` since v0.46 (`*_tokenizer_json`, sd.py:1780-1784). None of the engines' text
encoder files carries one, so `CLIP` passes `tokenizer_data={}` as before. Nor are v0.50's
seamless tiling (`VAE.seamless_pad` / `seamless_crop`, `ldm/modules/torus.py`) and the model
state a `CLIP.generate` keeps: no engine tiles or generates text.

A Krea 2 edit runs the forward of the comfyui-krea2edit node pack (v2.0.0, Apache-2.0,
`__init__.py`), what a ComfyUI user runs for it, on the path its `fit` mode takes. Re-sync it
like category 3 when the pack moves:

| upstream (comfyui-krea2edit `__init__.py`) | in offloader/ | what |
|---|---|---|
| `_imgids`, `_imgids_offset`, `_place_refs`, :30-81 | `krea2._imgids`, `_imgids_offset`, `_place_refs` | the references' positions, aligned on the target's grid or beside it |
| `_ref_attn_bias`, :170-199 | `krea2._ref_attn_bias` | the boost on the target's attention to a reference, no mask |
| `krea2_edit_forward`, :202-292; `Krea2EditModelPatch.patch`, :328-427 | `krea2.Krea2._edit_forward`, `Krea2.edit` | [text, references, target], the references fitted in pixels (`ref_native`, stride-1 positions) |
| `_fit_encode_image`, :107-151 | `krea2._fit_encode_image` | a reference fitted to the target in pixels and VAE-encoded, before sampling |
| `Krea2EditGroundedEncode`, :428-524 | `krea2.TextEncoder.encode` | the prompt encoded with the references in the user turn, their longest side capped |

MiniMax H3's latent upscaler is the community MiniMax H3 Latent Upscaler (3D) node
(LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler @ 40316cf, MIT,
`nodes/minimax_h3_latent_upscaler_3d.py`), as the experimental H3's `--hires` runs it (one pass,
fp16). Re-sync it like the Krea 2 pack when its commit moves:

| upstream (`minimax_h3_latent_upscaler_3d.py`) | in offloader/ | what |
|---|---|---|
| `LATENTS_MEAN`, `LATENTS_STD`, :83-98 | `minimax_h3_upscaler` | H3's video latent statistics, normalized around the pass |
| `ResBlockEmb3D`, `TemporalConv`, `LatentResizer3D` (`_forward_seg`), :160-343 | `minimax_h3_upscaler.LatentResizer3D` | the network, its module tree kept so the file loads strict; no attention blocks (forced off) |
| `_detect_arch`, :379-415 | `minimax_h3_upscaler._arch` | its size read off the file |
| `MinimaxH3LatentUpscaler3D.execute`, :520-602 | `minimax_h3_upscaler.LatentUpscaler` | the target dimensions on the 32 grid, the effective scale, fp16, the model back on the CPU |
| `BasicScheduler`'s denoise, nodes_custom_sampler.py:33-42 | `adapter.FlowSampler.set_timesteps(denoise=)` | a longer schedule's last steps, for the refine of a take |

Adding a text encoder: vendor its `comfy/text_encoders/` file and what it imports (category 1),
mirror its sd.py branch as the model's `TextEncoder` after `krea2.py`, then compare its
conditioning with ComfyUI's on the same prompt (and image).

Adding a transformer: vendor its `comfy/ldm/` model file and what it imports (category 1), write
its adapter on `adapter.BaseModel` after `flux3.py`, add it to `_comfy_model`, then compare its
images and speed against ComfyUI's on the same files and template graph.

### Offloading internals

| upstream | in offloader/ | what |
|---|---|---|
| per-block `prefetch_queue_pop` loop (e.g. `comfy/ldm/lightricks/av_model.py`) | `adapter.install_prefetch` | the same loop, through forward hooks on the diffusers transformer's block ModuleLists |
| `pinned_memory` internals | `adapter.install_pin_rollback_guard` | survive a transient `HostBuffer.truncate` failure, keeping ComfyUI's own recovery |
| the SDPA body in `comfy/ops.py` (:67-118) | `adapter.use_comfy_attention` | diffusers' attention through a copy of it |
| `pre_run` before sampling (`comfy/samplers.py`:1277); `cleanup`'s `current_patcher = None` after (`model_patcher.py`:1343-1344) | `prepare`; `_end_sampling` | a model declaring `current_patcher` gets its patcher for the run and drops it before the VAE decodes (Qwen-Image 2.1 frees its prefix cache) |
| each node's `load_models_gpu` (CLIPTextEncode, KSampler's `prepare_sampling`, `comfy/sampler_helpers.py`:201) after the teardown marks pins inactive (`execution.py`:578-580) | `prepare`, the encode boundary in `_finalize_pipe` | the encoder loads at encode, the sampling models before sampling |
| the per-node teardown in `execution.py` (:573-582) | `node_teardown`, `_end_sampling` | the sampler to VAE node boundary |
| `VAE.decode` / `encode` casting their input to the VAE's dtype (e.g. sd.py:1328) | `_finalize_pipe` | a diffusers VAE gets its input in its own dtype, float32 latents from ComfyUI's models included |
| the sampler on the patcher's `load_device` (`CFGGuider.sample`, `comfy/samplers.py`:1260) | `_finalize_pipe` | the pipeline's `_execution_device` pinned to it, wherever its modules sit |
| aimdo's `control.init` arguments in `main.py` | `pre_torch_init` | comfy-aimdo's allocator hooks before torch |
| the `ModelPatcher` constructor (`fast_disk`, as sd.py:2491 passes it) | `adapter.build_dynamic_patcher` | the storage policy of the streamed files |
| `PromptModelTracker` | `prepare` / `reclaim` | a generation is ComfyUI's prompt |

## The offloader's own glue: `offloader/comfy/__init__.py`

Not an edit of a ComfyUI file:

- It aliases this package as top-level `comfy`, and takes that name (`from comfy import X` goes by
  it), so the vendored imports resolve here with zero per-file edits, each file loaded once.
  Always import via `comfy.*`, never `offloader.comfy.*`.
- When `comfy_aimdo` (CUDA-only VBAR accelerator) is absent (CPU/MPS builds), it registers empty
  stand-in submodules in `sys.modules` so the verbatim `import comfy_aimdo.X` lines still resolve
  (`host_buffer`, `vram_buffer`, `model_vbar`, `torch`, `model_mmap`, `control`, `storage`,
  `malloc_graph`; add any new `comfy_aimdo.X` a re-sync brings in).
  comfy_aimdo's *usage* is gated on `memory_management.aimdo_enabled` (default False), but for
  `storage.fast_disk`, which Windows calls on a CPU too (`storage.py:80`): its stand-in answers
  None. Look for another such call in a re-sync. **No vendored file is edited for comfy_aimdo.**

## Dependency: `comfy_kitchen`, pip-installed, not vendored

Upstream `float.py` / `quant_ops.py` already wrap `import comfy_kitchen` in try/except and log a
warning when absent, so nothing is edited for it. comfy-kitchen is **pip-installed** into the
runtime venv (turboCLI `bash/turbo/build.sh`, pinned `0.2.45`, Apache-2.0): a native wheel, so it
is **not vendored** into `offloader/comfy/`. Present: `quant_ops.py` configures its backends (cuda
disabled unless torch cu130+, triton unless flagged) exactly as ComfyUI does, and
`offloader/adapter.py:use_kitchen_rope` routes diffusers' `apply_rotary_emb` via `ck.apply_rope1`
(the same fused kernel ComfyUI's `comfy/ldm/flux/math.py` uses).

Two caveats. comfy-kitchen is required: `model_prefetch.py` imports it unconditionally, and since
v0.45 `model_patcher.py` imports `model_prefetch`, so turboCLI installs it on every build. And a
version older than the tag's pin is not safe: `quant_ops.py`'s import block then fails as a whole,
silently disabling fp8 and the kitchen RoPE.

## Re-sync procedure

`sh tests/unit.sh test` does most of the checks: each copied file against the tag's, what we
mirror against its original. It downloads the commit of `offloader/comfy/__init__.py`, so update
that one first (step 2): what it then reports is the work of steps 1, 3 and 6. An original that
moved fails its test.

1. Copy the files of category 1 from the ComfyUI tag over `offloader/comfy/`
   (`git show <tag>:comfy/<file>`, `git archive <tag> comfy/<pkg>` for the packages), then check
   `git diff --stat` matches upstream's own diff between the two tags. Compare a tree with
   `diff --strip-trailing-cr`: the working copy's line endings are git's to set, so a plain
   `cmp` flags files that did not change.
2. Update the commits in this file, in `offloader/comfy/__init__.py` and in `README.md`, and the
   comfy-aimdo / comfy-kitchen versions in turboCLI `bash/turbo/build.sh`, along with the torch /
   torchvision / torchaudio the reference ComfyUI install runs.
3. Re-apply the 2 comment-outs of category 2 (grep the marker in the OLD tree first to relocate
   them if line numbers moved). If new upstream imports pull an off-path top-level module (like
   `node_helpers`), add a documented one-line comment-out there rather than vendoring the tail.
4. `sh tests/unit.sh test`, then `sh tests/unit.sh test gpu` on a GPU. The first runs with the
   comfy_aimdo stand-ins, as a CPU/MPS build does. If it can't start, a smoke test tells where: it
   must print `import OK` and `aimdo_enabled= False`, both as is and with the stand-ins forced:
   ```
   python -c "import offloader.comfy; import comfy.model_patcher, comfy.ops, comfy.utils, \
   comfy.memory_management as m; print('import OK; aimdo_enabled=', m.aimdo_enabled)"
   python -c "import sys; sys.modules['comfy_aimdo'] = None; import offloader.comfy; \
   import comfy.model_patcher, comfy.ops, comfy.utils, comfy.model_prefetch, \
   comfy.memory_management as m; print('import OK; aimdo_enabled=', m.aimdo_enabled)"
   ```
   On a GPU: ComfyUI's device probe fails without an NVIDIA driver, whatever the flags. On
   Modal, `test/modal.sh exec --gpu 'cd /opt/sky/gg.omega/turbo/backend && ../.venv/bin/python
   -c "..."'` runs them on the working trees.
5. Look for `FIXME` in `offloader/*.py`: a fix of ours that waits for ComfyUI's own. If the new
   tag has it, remove ours. Pending:
   - **`PrefixCache` in `qwen_image21.py`**, for ComfyUI's
     [PR 18686](https://github.com/Comfy-Org/ComfyUI/pull/18686), open on 2026-12-30, not in
     v0.50.0. The tag has it when `PrefixCache.layer` (ldm/qwen_image21/model.py:265-279) makes
     the stream `pin_modules` returns wait. Then remove the class, the line after it, the
     `comfy.model_prefetch` import and the mention in `implementation.md`. Keep `forward`'s
     `prefix_cache or {}`, for the runs without that cache (CPU, MPS, or no room for it).
6. Diff the upstream code listed in category 3 between the two tags, port any change into
   `offloader/` and update the cited line numbers, here, in comments and in `implementation.md`:
   `python tests/cite_map.py <old ComfyUI> <new ComfyUI> [--apply] <file>...` re-points them and
   flags the ranges to read by hand.
7. `sh tests/unit.sh bench` and `bench gpu`: a slower ComfyUI shows there. Keep the new values
   when the change is meant.
8. Verify on CUDA at 512² (seed 42), keeping runs short: flux2-4b, comfy-krea2-turbo and (CPU)
   flux2-4b give the same md5 before and after, unless upstream changed numerics on purpose;
   then compare against the ComfyUI install at the same tag, same files and template graph. For
   the VAE, decode one latent with a comfy- engine and with ComfyUI and compare the images.
   comfy-minimax-h3-image's images are identical with ComfyUI's (`test/modal.sh run --big
   --repeat 2 --comfy /opt/ComfyUI comfy-minimax-h3-image`): its 6 steps turn any drift into
   another picture, so a mirror off by a bf16 rounding shows there first.
   Then with little VRAM, where the weights and Qwen-Image 2.1's prefix cache stream: on the
   L40S, `test/modal.sh run --free 3.6 --mode image-to-image comfy-qwen-image-2-1-turbo` must
   give the image it gives with all of it (`SAME`). Run that engine on the CPU too: it takes
   another path there, which v0.50 broke unnoticed.
   The test laptop throttles: interleave the runs (A, B, A, B) and trust a delta only once a
   second pair reproduces it.
