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

# The tests of offloader/ideogram4.py.

import torch

import helper

from offloader import ideogram4

import comfy.text_encoders.ideogram4

from comfy.ldm.ideogram4.model import IMAGE_POSITION_OFFSET, Ideogram4Transformer2DModel

CPU = torch.device("cpu")

CONFIG = {"in_channels": 128, "num_layers": 2, "ref_in_channels": 512, "num_attention_heads": 1,
          "attention_head_dim": 256, "intermediate_size": 64, "adaln_dim": 32,
          "llm_features_dim": 48}


class Model(helper.Test):
    def setUp(self):
        self.enterContext(torch.inference_mode())

    def save(self):
        helper.tiny_model(self, ideogram4, {"image_model": "ideogram4", **CONFIG})

        self.patch(helper.original("comfy.supported_models").Ideogram4, "unet_extra_config", {})

        return helper.save_model(self, Ideogram4Transformer2DModel, **CONFIG)


class Detect(helper.Test):
    def test(self):
        """The settings that ComfyUI reads off the same file, 4.6's and 4's."""
        for channels in 512, None:
            helper.detect(self, ideogram4, Ideogram4Transformer2DModel, num_layers=3,
                          ref_in_channels=channels)


class Ideogram4Init(helper.Test):
    def test(self):
        model = ideogram4.Ideogram4(torch.nn.Identity(), {"a": 1}, torch.bfloat16)

        self.assertEqual((model.config.a, model._shapes), (1, (None, None)))


class Ideogram4Dtype(helper.Test):
    def test(self):
        model = ideogram4.Ideogram4(torch.nn.Identity(), {}, torch.bfloat16)

        self.assertEqual((model.dtype, model.get_dtype()), (torch.float32, torch.bfloat16))


def sequence(text, refs, image):
    """The ids and the roles of a sequence, as diffusers' pipeline packs them."""
    positions, start = [torch.arange(text)[:, None].expand(text, 3)], text

    for h, w in refs:
        positions.append(grid(h, w, start))

        start += max(h, w) + 1

    positions.append(grid(*image, IMAGE_POSITION_OFFSET))

    positions = torch.cat(positions)

    indicator = torch.full((len(positions),), 2)

    indicator[:text] = ideogram4.LLM_TOKEN_INDICATOR

    return positions[None], indicator[None]


def grid(h, w, start):
    return torch.cartesian_prod(torch.zeros(1, dtype=torch.int64), torch.arange(h),
                                torch.arange(w)) + start


class Ideogram4GetShapes(helper.Test):
    def test(self):
        model = ideogram4.Ideogram4(torch.nn.Identity(), {}, torch.float32)

        ids = sequence(7, [(2, 3), (4, 1)], (5, 6))

        shapes = model._get_shapes(*ids)

        self.assertEqual(shapes, [(2, 3), (4, 1), (5, 6)])

        # NOTE: The same ids are only read once.
        self.assertIs(model._get_shapes(*ids), shapes)


class Ideogram4Forward(Model):
    def check(self, models, batch=1, refs=()):
        model, original = models

        transformer = original.diffusion_model

        x, context = helper.noise(batch, 128, 4, 6), helper.noise(batch, 9, 48, seed=1)

        refs = [helper.noise(batch, 128, 2 * h, 2 * w, seed=2) for h, w in refs]

        tokens = [transformer._ref_to_tokens(original.process_latent_in(ref)) for ref in refs]

        positions, indicator = sequence(9, [size for _, *size in tokens], (4, 6))

        states = torch.zeros(batch, positions.shape[1], 128)

        states[:, -24:] = transformer._img_to_tokens(x)

        references = None

        if refs:
            references = torch.cat([torch.zeros(batch, 9, 512), *(ref for ref, *_ in tokens)], 1)

        # NOTE: The pipeline's time goes the other way.
        value, = model(states, torch.full((batch,), 0.25), context, positions, indicator,
                       references)

        expected = helper.step(original, x, torch.full((batch,), 0.75), cross_attn=context,
                               reference_latents=refs or None)

        self.assertEqual(value.shape, states.shape)

        self.same(value[:, -24:], -transformer._img_to_tokens(expected.float()))

        self.assertFalse(value[:, :-24].any())

    def test(self):
        path = self.save()

        for dtype in torch.float32, torch.bfloat16:
            models = helper.models(ideogram4, path, dtype)

            self.check(models)
            self.check(models, batch=2, refs=[(2, 3), (1, 2)])

    def bench(self):
        model, _ = ideogram4.load(self.save(), {}, CPU, torch.float32)

        positions, indicator = sequence(16, [], (16, 16))

        x, context = helper.noise(1, 272, 128), helper.noise(1, 16, 48)

        return torch.inference_mode()(lambda: model(x, torch.ones(1), context, positions,
                                                    indicator))


class TextEncoderInit(helper.Test):
    def test(self):
        helper.tiny_qwen3vl(self, "qwen3vl_8b")

        path = helper.save_clip(self, comfy.text_encoders.ideogram4.te_qwen3vl())

        clip, original = helper.clips(self, ideogram4, path, "ideogram4", "QWEN3VL_8B")

        self.same(clip.encode("a cat"), original.encode("a cat"))


class Load(Model):
    def test(self):
        model, unexpected = ideogram4.load(self.save(), {"a": 1}, CPU, torch.float32,
                                           compute_dtype=torch.bfloat16)

        self.assertEqual((unexpected, model.config.a, model.get_dtype()), ([], 1, torch.bfloat16))
