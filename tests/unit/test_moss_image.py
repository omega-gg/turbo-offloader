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

# The tests of offloader/moss_image.py.

from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn.functional as F

import helper

from offloader import adapter, moss_image

import comfy.text_encoders.moss_image

from comfy.ldm.moss_image.model import MOSSImage

CPU = torch.device("cpu")


class Model(helper.Test):
    """A tiny MOSS-Image, which its file tells all of."""

    def setUp(self):
        self.enterContext(torch.inference_mode())

    def save(self, **config):
        return helper.save_model(self, MOSSImage, dim=128, ffn_dim=64, num_heads=1, num_layers=3,
                                 **config)


class Detect(helper.Test):
    def test(self):
        """The settings that ComfyUI reads off the same file."""
        for config in {"dim": 256, "ffn_dim": 64, "num_heads": 2, "num_layers": 3}, \
                {"dim": 128, "ffn_dim": 128, "num_heads": 1, "fused_qkv": True}:
            helper.detect(self, moss_image, MOSSImage, **config)


class Process(helper.Test):
    def test(self):
        config = helper.original("comfy.supported_models").MOSSImage({})

        for sd in {"rope.bands": 1, "a": 2}, {"a": 2}:
            self.assertEqual(moss_image._process(dict(sd)),
                             config.process_unet_state_dict(dict(sd)))


class Scale(helper.Test):
    def test(self):
        node = helper.original("comfy_extras.nodes_post_processing").ImageScaleToTotalPixels

        for size in (96, 64), (50, 130):
            image = adapter.load_image(helper.picture(*size))

            self.same(moss_image._scale(image, 0.01, 16),
                      node.execute(image, "lanczos", 0.01, 16).result[0])

    def bench(self):
        image = helper.noise(1, 256, 256, 3).sigmoid()

        return lambda: moss_image._scale(image, 0.25, 16)


class Shrink:
    """A VAE that only shrinks pictures, 16 times: diffusers' for us, ComfyUI's for its nodes."""

    def encode(self, image):
        # NOTE: ComfyUI's takes them from 0 to 1, the channels last.
        comfy = image.shape[-1] == 3

        latent = F.avg_pool2d(image.movedim(-1, 1) * 2 - 1 if comfy else image, 16)

        latent = latent.repeat(1, 43, 1, 1)[:, :128]

        return latent if comfy else SimpleNamespace(
            latent_dist=SimpleNamespace(mode=lambda: latent))


class Encode(helper.Test):
    def test(self):
        image = helper.noise(1, 32, 48, 3).sigmoid()

        self.assertLess((moss_image._encode(Shrink(), image)
                         - Shrink().encode(image)).abs().max(), 1e-6)


class Skip(helper.Test):
    def test(self):
        self.assertEqual(moss_image._skip({"img": 1}, {"original_block": 2}), {"img": 1})


class MOSSImageInit(helper.Test):
    def test(self):
        model = moss_image.MOSSImage(torch.nn.Identity(), {"a": 1}, torch.float32)

        self.assertEqual((model.config.a, model._refs, model._ref_kv), (1, None, None))


def references(pictures, vae):
    """The references of an edit, as ComfyUI's nodes make them for the edit LoRA."""
    scale = helper.original("comfy_extras.nodes_post_processing").ImageScaleToTotalPixels

    node = helper.original("comfy_extras.nodes_moss_image").TextEncodeMOSSImageEdit

    images = {"image_%d" % index: scale.execute(adapter.load_image(picture), "lanczos", 1.0,
                                                16).result[0]
              for index, picture in enumerate(pictures)}

    clip = SimpleNamespace(tokenize=lambda *args, **options: None,
                           encode_from_tokens_scheduled=lambda tokens: [[None, {}]])

    (_, options), = node.execute(clip, "", "Moss-Image-Edit", images, vae).result[0]

    return options


class MOSSImageEdit(helper.Test):
    def test(self):
        model = moss_image.MOSSImage(torch.nn.Identity(), {}, torch.float32)

        pictures = [helper.picture(96, 64), helper.picture(64, 64, seed=1)]

        options = references(pictures, Shrink())

        self.assertEqual(options["reference_latents_method"], moss_image._METHOD)

        with model.edit(pictures, Shrink()):
            for value, expected in zip(model._refs, options["reference_latents"]):
                self.assertLess((value - expected).abs().max(), 1e-6)

            self.assertEqual(len(model._refs), 2)

            model._ref_kv = 1

        self.assertEqual((model._refs, model._ref_kv), (None, None))


class MOSSImageExtraConds(Model):
    def test(self):
        """The references' keys and values are computed once, whoever asks first."""
        model, _ = moss_image.load(self.save(), {}, CPU, torch.float32)

        model.extra_conds(CPU)

        self.assertIsNone(model._ref_kv)

        model._refs = [helper.noise(1, 128, 4, 4)]

        model.extra_conds(CPU)

        expected = model.diffusion_model.preprocess_refs(model._refs)

        self.same(model._ref_kv, expected)

        value = model._ref_kv

        model.extra_conds(CPU)

        self.assertIs(model._ref_kv, value)


class MOSSImageForward(Model):
    def check(self, models, batch=1, refs=(), skip=()):
        model, original = models

        x, context = helper.noise(batch, 128, 4, 6), helper.noise(batch, 5, 4096, seed=1)

        refs = [helper.noise(1, 128, *size, seed=2) for size in refs]

        model._refs, model._ref_kv = refs or None, None

        # NOTE: The sigma comes as the pipeline has it, one for the batch.
        value, = model(x, torch.tensor(0.7), context, skip)

        options = {"patches_replace": {"dit": {("single_block", index): lambda args, extra: args
                                               for index in skip}}}

        expected = helper.step(original, x, torch.full((batch,), 0.7), options,
                               cross_attn=context, reference_latents=refs,
                               reference_latents_method=moss_image._METHOD)

        self.same(value, expected.float())

        return value

    def test(self):
        for dtype in torch.float32, torch.bfloat16:
            models = helper.models(moss_image, self.save(), dtype)

            value = self.check(models)

            self.check(models, batch=2, refs=[(4, 4), (2, 6)])

            skipped = self.check(models, skip=[1])

            self.assertGreater((value - skipped).abs().max(), 1e-3)

    def bench(self):
        model, _ = moss_image.load(self.save(), {}, CPU, torch.float32)

        x, context = helper.noise(1, 128, 16, 16), helper.noise(1, 16, 4096)

        return torch.inference_mode()(lambda: model(x, torch.ones(1), context))


class MOSSImageLoraKeys(Model):
    def test(self):
        for config in {}, {"fused_qkv": True}:
            models = helper.models(moss_image, self.save(**config))

            models[0].other = torch.nn.Linear(1, 1)

            self.assertEqual(models[0].lora_keys(), helper.lora_keys(models[1]))

    def bench(self):
        return moss_image.load(self.save(fused_qkv=True), {}, CPU, torch.float32)[0].lora_keys


class TextEncoderInit(helper.Test):
    def test(self):
        from comfy.text_encoders import qwen35

        sizes = dict(hidden_size=32, intermediate_size=32, num_hidden_layers=4,
                     num_attention_heads=1, num_key_value_heads=1, head_dim=32,
                     linear_num_key_heads=1, linear_num_value_heads=1, lm_head=False,
                     vision=dict(hidden_size=32, num_heads=2, intermediate_size=32, depth=1))

        self.enterContext(mock.patch.dict(qwen35.QWEN35_MODELS, {"qwen35_9b": sizes}))

        path = helper.save_clip(self, comfy.text_encoders.moss_image.te())

        clip, original = helper.clips(self, moss_image, path, "moss_image", "QWEN35_9B")

        self.same(clip.encode("a cat"), original.encode("a cat"))


class Load(Model):
    def test(self):
        model, unexpected = moss_image.load(self.save(), {"a": 1}, CPU, torch.float32,
                                            compute_dtype=torch.bfloat16)

        self.assertEqual((unexpected, model.config.a, model.dtype), ([], 1, torch.bfloat16))
