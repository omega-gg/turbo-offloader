#==================================================================================================
#
#   Copyright (C) 2026-2026 turbo-offloader authors. <https://omega.gg/turbo-offloader>
#
#   Author: Benjamin Arnaud. <https://bunjee.me> <bunjee@omega.gg>
#
#   This file is part of turbo-offloader.
#
#   - GNU General Public License Usage:
#   This file may be used under the terms of the GNU General Public License version 3 as published
#   by the Free Software Foundation and appearing in the LICENSE.md file included in the packaging
#   of this file. Please review the following information to ensure the GNU General Public License
#   requirements will be met: https://www.gnu.org/licenses/gpl.html.
#
#==================================================================================================
#
#   ComfyUI's MiniMax H3, the audio-video model, behind the calls a pipeline makes. The
#   transformer is ComfyUI's own (comfy/ldm/minimax/model.py, vendored), and so are the text
#   encoder and the two VAEs. What ComfyUI keeps around them is mirrored here, citing its lines
#   (v0.46.4):
#
#     - model_detection.py:401-434, the settings read off the file, its audio branch (detect);
#     - supported_models.MiniMaxH3 (supported_models.py:987-1013) with ModelSamplingAV
#       (model_sampling.py:289-357): flow sampling at shift 12, ModelSamplingDiscreteFlow's
#       multiplier, the audio stream carried at audio_scale = shift / audio_shift (sampling);
#     - model_base.MiniMaxH3 and _apply_model (model_base.py:223-265, 2226-2307), the model ComfyUI
#       samples on the flat pack of the video and audio latents (samplers.py:1281-1284), with
#       MiniMaxH3ImageToVideo's keyframes (nodes_minimax_h3.py:150-179) at cfg 1, one branch
#       (MiniMaxH3, over adapter.BaseModel);
#     - MiniMaxH3ReferenceToVideo's references and MiniMaxH3AddGuide's frames and audio
#       (nodes_minimax_h3.py:87-95, 182-381), loaded as LoadImage and LoadAudio load them
#       (MiniMaxH3.reference_to_video, add_guide);
#     - model_lora_keys_unet's entries for it (lora.py:421-432, lora_keys);
#     - CLIPLoader of type minimax on the Qwen3-VL 32B file, as MiniMaxH3ImageToVideo encodes
#       with it (nodes_minimax_h3.py:172-173, TextEncoder).
#
#==================================================================================================

import math

import torch

from . import adapter
from . import minimax_h3_image as h3_image

import comfy.audio
import comfy.ldm.minimax.model as h3
import comfy.utils

# supported_models.MiniMaxH3's sampling_settings: the video stream's flow shift and the audio's.
SHIFT       = 12.0
AUDIO_SHIFT = 3.0

# nodes_minimax_h3.py's (32-36): the reference videos' canvas, at 24 fps.
BASE_SHORT_EDGE = 768
MAX_PIXELS      = 768 * 1344
FPS             = 24

# ref_image_size "max": reference pictures are shrunk to this short edge, never enlarged.
REF_IMAGE_SHORT_EDGE = 2048


def detect(sd, config):
    """model_detection.py:401-434 (no key prefix), the audio branch: the image branch's settings
    (minimax_h3_image.detect), the audio stream's on top, then the file's metadata `config`."""
    out = h3_image.detect(sd, config)

    out["image_model"] = "minimax_h3"
    out["audio_latents_dim"] = (sd["final_layer.audio_out.weight"].shape[0]
                                // config.get("pdd_steps", 1))

    out.update(config)
    return out


def _resize(image, width, height, crop):
    """_resize (nodes_minimax_h3.py:80-84): the IMAGE through common_upscale, lanczos."""
    samples = image[..., :3].movedim(-1, 1)
    return comfy.utils.common_upscale(samples, width, height, "lanczos", crop).movedim(1, -1)


def _canvas(width, height):
    """adapt_canvas (nodes_minimax_h3.py:67-78): a 768 short edge within 768*1344 pixels, each
    side on the 32 grid."""
    ratio = width / height
    w, h = (BASE_SHORT_EDGE * ratio, BASE_SHORT_EDGE) if ratio >= 1.0 else \
           (BASE_SHORT_EDGE, BASE_SHORT_EDGE / ratio)
    if w * h > MAX_PIXELS:
        s = math.sqrt(MAX_PIXELS / (w * h))
        w, h = w * s, h * s
    grid = h3_image._GRID
    return max(grid, round(w / grid) * grid), max(grid, round(h / grid) * grid)


def _encode(vae, image):
    """VAE.encode of an IMAGE (sd.py:1518-1567), one frame or a video's: in [-1, 1], its frames
    on the time axis, its latent in float32 where the IMAGE is."""
    return vae.encode(image.movedim(-1, 0).unsqueeze(0) * 2.0 - 1.0).latent_dist.mode()


def _soundtrack(path):
    """A reference video's own soundtrack, or None for a silent file."""
    import av

    with av.open(path) as container:
        if not container.streams.audio:
            return None
    return adapter.load_audio(path)


def _encode_audio(audio_vae, audio):
    """_encode_ref_audio (nodes_minimax_h3.py:87-95): the AUDIO resampled to the VAE's rate, then
    encoded as VAE.encode takes it, vae_encode_crop_pixels (sd.py:1250-1272) cutting it to a
    whole number of latent frames, centered, and to the VAE's 2 channels, a mono one repeated;
    its latent and length."""
    waveform, rate = audio["waveform"], audio["sample_rate"]
    if rate != audio_vae.audio_sample_rate:
        waveform = comfy.audio.resample(waveform, rate, audio_vae.audio_sample_rate)
    samples = waveform[:1].movedim(1, -1)
    length, ratio = samples.shape[1], audio_vae.downscale_ratio
    if length % ratio:
        samples = samples.narrow(1, (length % ratio) // 2, length // ratio * ratio)
    channels = audio_vae.output_channels
    if samples.shape[-1] > channels:
        samples = samples[..., :channels]
    elif samples.shape[-1] < channels:
        samples = torch.nn.functional.pad(samples, (0, channels - samples.shape[-1]),
                                          mode=audio_vae.pad_channel_value)
    z = audio_vae.encode(samples.movedim(-1, 1)).latent_dist.mode()
    return z, z.shape[-1]


def sampling(weight_file):
    """ModelSamplingAV (model_sampling.py:289-357) for adapter.FlowSampler: flow at SHIFT
    (comfy_sampler passes it) with the default multiplier, the model's timestep sigma × 1000. The
    audio stream rides the same schedule, scaled by MiniMaxH3.audio_scale."""
    return {"multiplier": 1000.0}


class MiniMaxH3(adapter.BaseModel):
    """model_base.MiniMaxH3 around ComfyUI's transformer: the flat pack of the video
    (1, 24, t, h, w) and audio (1, 32, 2, t) latents, the sigma × 1000 as its timestep, and the
    conditions extra_conds made once for the generation. Its forward is _apply_model's
    (model_base.py:223-265): the pack cast to the compute dtype and split into its two latents,
    ComfyUI's transformer run on them, its two outputs packed back in float32 as ComfyUI samples
    in."""

    memory_usage_factor = 0.114  # supported_models.MiniMaxH3's

    # The sampler carries the audio stream at this scale (MiniMaxH3.audio_scale, ModelSamplingAV).
    audio_scale = SHIFT / AUDIO_SHIFT

    def reference_to_video(self, references, vae, audio_vae, width, height, frame_count,
                           ref_image_size="match"):
        """MiniMaxH3ReferenceToVideo (nodes_minimax_h3.py:259-381) on `references`, PIL images,
        {"video": path} and audio paths in order: the images first, each down to the output's area
        on the 32 grid (`ref_image_size` "match") or to a 2048 short edge ("max", the node's best
        identity, slower) and encoded, then the videos (330-366: their frames on the
        reference canvas, never up, cut to the output's `frame_count` then down to 17k+5 frames,
        Qwen seeing them at 2 fps, the VAE every frame, and the file's own soundtrack as the
        node's ref_video_audio, whole, its <Audio j> first), then each audio loaded, resampled
        and encoded. Returns the items the tokenizer presents (<Picture i>, <Video k>, <Audio j>)
        and the reference blocks the DiT reads."""
        items, refs = [], []

        for image in (r for r in references if not isinstance(r, (str, dict))):
            image = adapter.load_image(image)
            h, w = image.shape[1], image.shape[2]
            if ref_image_size == "match":
                scale = min(1.0, math.sqrt((width * height) / (w * h)))
            else:
                scale = min(1.0, REF_IMAGE_SHORT_EDGE / min(w, h))
            grid = h3_image._GRID  # nodes_minimax_h3.py's, the reference images'
            tw = max(grid, round(w * scale / grid) * grid)
            th = max(grid, round(h * scale / grid) * grid)
            resized = _resize(image[:1], tw, th, "disabled")
            items.append({"type": "image", "data": resized})
            refs.append({"kind": "image", "latent_h": th // 16, "latent_w": tw // 16,
                         "latent": _encode(vae, resized)})

        for video in (r for r in references if isinstance(r, dict)):
            # The output's frames at most, cut before the resize: the same frames, less work.
            frames = adapter.load_video(video["video"], frame_count)
            vh, vw = frames.shape[1], frames.shape[2]
            cw, ch = _canvas(vw, vh)
            if vw * vh < cw * ch:  # never up: the video's own size on the grid
                grid = h3_image._GRID
                cw, ch = (max(grid, round(side / grid) * grid) for side in (vw, vh))
            n = frames.shape[0]
            if n < 5:
                raise ValueError("MiniMax H3 reference videos need at least 5 frames")
            frames = _resize(frames[:n - (n - 5) % 17], cw, ch, "disabled")
            soundtrack = _soundtrack(video["video"])
            audio_latent, length = (None, 0)
            if soundtrack is not None:
                items.append({"type": "audio"})
                audio_latent, length = _encode_audio(audio_vae, soundtrack)
            sampled = frames[::FPS // 2]
            items.append({"type": "video", "data": sampled,
                          "timestamps": [i / 2.0 for i in range(sampled.shape[0])]})
            z = _encode(vae, frames)
            refs.append({"kind": "video_audio" if length else "video", "latent_t": z.shape[2],
                         "latent_h": ch // 16, "latent_w": cw // 16, "ref_audio_t": length,
                         "latent": z, "audio_latent": audio_latent})

        for path in (r for r in references if isinstance(r, str)):
            items.append({"type": "audio"})
            z, length = _encode_audio(audio_vae, adapter.load_audio(path))
            refs.append({"kind": "audio", "ref_audio_t": length, "audio_latent": z})

        return items, refs

    def encode_video(self, path, vae, frame_count, audio_vae=None):
        """A video's frames, the output's at most, through the video VAE at their own size, and
        with `audio_vae` its soundtrack through it, with the soundtrack itself (None for a silent
        file or without): a take's latents made of a video (turboCLI's source=, a take worked on
        in post or without its latents)."""
        soundtrack = None if audio_vae is None else _soundtrack(path)
        return (_encode(vae, adapter.load_video(path, frame_count)),
                None if soundtrack is None else _encode_audio(audio_vae, soundtrack)[0],
                soundtrack)

    def add_guide(self, keyframes, shapes, frame_idx, vae=None, image=None, audio_vae=None,
                  audio=None):
        """MiniMaxH3AddGuide (nodes_minimax_h3.py:182-256) for latents of `shapes`: a PIL image
        center-cropped to the canvas and encoded, or an audio path encoded and cut to what is left
        of the soundtrack, anchored at `frame_idx` (negative: from the end), appended to
        `keyframes`."""
        video = shapes[0]
        frame_count = sum(h3.FRAME_PER_TOKEN[k % 5] for k in range(video[2]))
        index = frame_idx if frame_idx >= 0 else frame_count + frame_idx
        if index < 0 or index + 1 > frame_count:
            raise ValueError("frame_idx {} is outside the video's {} frames".format(
                frame_idx, frame_count))

        keyframe = {"resolved_frame_index": index}
        if image is not None:
            frames = _resize(adapter.load_image(image), video[4] * 16, video[3] * 16, "center")
            keyframe["latent"] = _encode(vae, frames)
        if audio is not None:
            z, length = _encode_audio(audio_vae, adapter.load_audio(audio))
            # the streams share one time axis: FRAME_RESCALE audio frames per pixel frame
            limit = math.floor(shapes[1][-1] - h3.FRAME_RESCALE * index)
            if limit < 1:
                raise ValueError("frame_idx {} is past the end of the video's audio track".format(
                    frame_idx))
            keyframe["audio_latent"] = z[..., :limit].clone() if length > limit else z
        keyframes.append(keyframe)

    def extra_conds(self, context, tags, keyframes, shapes, seed, device, refs=None):
        """MiniMaxH3.extra_conds (model_base.py:2256-2309) for latents of `shapes` (the video's and
        the audio's): the text through the condition projection and the token refiner once, and
        the payload (the token tags, the keyframes, the references, their latents, KSampler's seed,
        the audio scale, the packed layout). Before sampling, as ComfyUI makes them."""
        context = self.diffusion_model.preprocess_text_embeds(
            context.to(device=device, dtype=self._dtype))

        payload = {}
        if tags is not None:
            payload["text_token_tags"] = tags.cpu()
        if keyframes:
            payload["keyframes"] = keyframes
        if refs:
            payload["refs"] = refs
        # _cond_latents (model_base.py:2304-2309): the keyframes' latents, then the references',
        # those they have (a reference video without a soundtrack has no audio latent)
        refs = refs or []
        payload["cond_video_latents"] = [b["latent"] for b in keyframes + refs
                                         if b.get("latent") is not None]
        payload["cond_audio_latents"] = [b["audio_latent"] for b in keyframes + refs
                                         if b.get("audio_latent") is not None]
        payload["seed"] = seed
        payload["audio_scale"] = self.audio_scale

        video = shapes[0]
        payload["layout"] = h3.PackedLayout(context.shape[1], video[2], (video[3] + 1) // 2 * 2,
                                            (video[4] + 1) // 2 * 2, shapes[1][-1],
                                            keyframes=payload.get("keyframes"),
                                            refs=payload.get("refs"))

        return {"context": context, "minimax_payload": payload, "latent_shapes": shapes}

    def forward(self, hidden_states, timestep, context, minimax_payload, latent_shapes,
                sample_sigmas, return_dict=False):
        options = self.transformer_options()
        options["sample_sigmas"] = sample_sigmas  # samplers.py:1228-1229

        t = timestep.float().reshape(-1).expand(hidden_states.shape[0])

        x = comfy.utils.unpack_latents(hidden_states.to(self._dtype), latent_shapes)

        out = self.diffusion_model(x, t, context.to(self._dtype), transformer_options=options,
                                   minimax_payload=minimax_payload)

        return (comfy.utils.pack_latents(out)[0].float(),)

    def lora_keys(self):
        return h3_image.lora_keys(self, super().lora_keys())


class TextEncoder(h3_image.TextEncoder):
    """CLIPLoader of type minimax on ComfyUI's Qwen3-VL 32B file, as minimax_h3_image's;
    `encode` is MiniMaxH3ImageToVideo's (nodes_minimax_h3.py:172-173)."""

    def encode(self, text, images=(), items=None):
        """The conditioning and its token tags: the keyframes as the node sized them, each
        labeled "<Picture n>: " before the prompt (the tokenizer's default), or
        MiniMaxH3ReferenceToVideo's reference `items` (nodes_minimax_h3.py:374)."""
        cond, extra = self.encode_from_tokens(self.tokenize(text, images=list(images),
                                                            minimax_ref_items=items))

        return cond, extra.get("minimax_token_tags")


def load(weight_file, config, load_device, dtype, **options):
    """ComfyUI's transformer for its file, behind the call the pipeline makes."""
    file_config = h3_image._config(weight_file)

    def build(sd, operations):
        return h3.MiniMaxH3Model(**detect(sd, file_config), dtype=dtype, operations=operations)

    return MiniMaxH3.load(build, weight_file, config, load_device, dtype, **options)
