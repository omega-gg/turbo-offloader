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
#   ComfyUI's Ideogram 4.6, behind the call diffusers' Ideogram46Pipeline makes. The transformer is
#   ComfyUI's own (comfy/ldm/ideogram4/model.py, vendored), and so is the text encoder. What
#   ComfyUI keeps around them is mirrored here, citing its lines (v0.50.0):
#
#     - model_detection.py:1030-1037, the settings read off the file (detect);
#     - model_base.Ideogram4 (model_base.py:2889-2913), the model ComfyUI samples (Ideogram4, over
#       adapter.BaseModel), on Ideogram46's latent format (supported_models.py:2051-2057);
#     - CLIPLoader of type ideogram4 on a Qwen3-VL-8B file (sd.py:2158-2161, TextEncoder).
#
#==================================================================================================

import torch
import torch.nn.functional as F

from . import adapter

import comfy.latent_formats
import comfy.ldm.ideogram4.model as ideogram4
import comfy.text_encoders.ideogram4

LLM_TOKEN_INDICATOR = 3  # a text token, in the pipeline's packed sequence


def detect(sd):
    """model_detection.py:1030-1037 (no key prefix): the transformer's settings off its file."""

    channels = sd["final_layer.linear.weight"].shape[0]

    config = {"in_channels": channels, "num_layers": adapter.count_blocks(sd, "layers.{}.")}
    if "ref_latent_proj.weight" in sd:
        config["ref_in_channels"] = channels * 4
    return config


class Ideogram4(adapter.BaseModel):
    """model_base.Ideogram4 around ComfyUI's transformer, called the way diffusers'
    Ideogram46Pipeline calls its own: one packed sequence [text, references, image] with its
    (t, h, w) ids and each token's role, the text whole, its assistant turn too, which ComfyUI's
    model leaves out itself when there are references. Its forward is _apply_model's
    (model_base.py:229-271): the latents and conditioning cast to the compute dtype, ComfyUI's
    transformer run on them, its output in float32 as ComfyUI samples in."""

    latent_format = comfy.latent_formats.Ideogram46()

    def __init__(self, diffusion_model, config, dtype):
        super().__init__(diffusion_model, config, dtype)
        self._shapes = (None, None)  # the grids of the last ids, read once per run

    @property
    def dtype(self):
        """What the pipeline casts its inputs to, the timestep among them: ComfyUI keeps that one
        in float32."""
        return torch.float32

    def _get_shapes(self, position_ids, indicator):
        """Each grid's (h, w), the references' then the image's, off their ids: a grid's t is the
        position it starts at."""
        if self._shapes[0] is not position_ids:
            ids = position_ids[0][indicator[0] != LLM_TOKEN_INDICATOR]
            t = ids[:, :1]
            self._shapes = (position_ids,
                            adapter.id_grids(torch.cat([t, ids[:, 1:] - t], dim=1), 0))
        return self._shapes[1]

    def forward(self, hidden_states, timestep, encoder_hidden_states, position_ids, indicator,
                reference_hidden_states=None, **kwargs):
        dtype = self._dtype
        batch, length, _ = hidden_states.shape

        *refs, (h, w) = self._get_shapes(position_ids, indicator)

        model = self.diffusion_model

        x = model._tokens_to_img(hidden_states[:, -h * w:], h, w).to(dtype)

        ref_latents = None
        if refs:
            sizes = [rh * rw for rh, rw in refs]
            tokens = reference_hidden_states[:, -sum(sizes):].split(sizes, dim=1)
            # _ref_to_tokens (ideogram4/model.py:294-300), undone.
            ref_latents = [t.reshape(batch, rh, rw, 2, 2, 2, 2, -1).permute(0, 7, 4, 6, 1, 3, 2, 5)
                           .reshape(batch, -1, rh * 2, rw * 2).to(dtype)
                           for t, (rh, rw) in zip(tokens, refs)]

        out = model(x, 1.0 - timestep, context=encoder_hidden_states.to(dtype),
                    ref_latents=ref_latents, transformer_options=self.transformer_options())

        # The pipeline reads the image's part of the sequence, its velocity toward the image.
        return (F.pad(-model._img_to_tokens(out.float()), (0, 0, length - h * w, 0)),)


class TextEncoder(adapter.CLIP):
    """CLIPLoader of type ideogram4 on ComfyUI's Qwen3-VL-8B file (sd.py:2158-2161); the pipeline
    encodes through CLIPTextEncode's `encode`."""

    def __init__(self, path):
        sd = adapter.qwen3vl_sd(adapter.load_clip_sd(path))

        super().__init__(comfy.text_encoders.ideogram4.te_qwen3vl(**adapter.llama_detect(sd)),
                         comfy.text_encoders.ideogram4.Ideogram4Qwen3VLTokenizer, sd)


def load(weight_file, config, load_device, dtype, **options):
    """ComfyUI's transformer for its file, behind the call diffusers' pipeline makes."""

    def build(sd, operations):
        return ideogram4.Ideogram4Transformer2DModel(**detect(sd), dtype=dtype,
                                                     operations=operations)

    return Ideogram4.load(build, weight_file, config, load_device, dtype, **options)
