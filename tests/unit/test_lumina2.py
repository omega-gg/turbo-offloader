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

# The tests of offloader/lumina2.py.

import torch

import helper

from offloader import lumina2

import comfy.text_encoders.z_image

from comfy.ldm.lumina.model import NextDiT

CPU = torch.device("cpu")

CONFIG = {"image_model": "lumina2", "patch_size": 2, "in_channels": 16, "dim": 256,
          "cap_feat_dim": 48, "n_layers": 2, "qk_norm": True, "n_heads": 2, "n_kv_heads": 2,
          "axes_dims": [32, 48, 48], "axes_lens": [1536, 512, 512], "rope_theta": 256.0,
          "ffn_dim_multiplier": 8.0 / 3.0, "z_image_modulation": True, "time_scale": 1000.0,
          "pad_tokens_multiple": 32}


class Model(helper.Test):
    def setUp(self):
        self.enterContext(torch.inference_mode())

    def save(self):
        helper.tiny_model(self, lumina2, CONFIG)

        return helper.save_model(self, NextDiT, **CONFIG)


class Detect(helper.Test):
    def test(self):
        """The settings that ComfyUI reads off the same file."""
        sizes = {**CONFIG, "dim": 3840, "n_heads": 30, "n_kv_heads": 30, "n_layers": 3}

        for config in {}, {"siglip_feat_dim": 1152}:
            helper.detect(self, lumina2, NextDiT, **sizes, **config)

        # NOTE: ComfyUI takes a file without this one for another model.
        sd = {"cap_embedder.1.weight": torch.empty(3840, 2560, device="meta")}

        self.assertNotIn("pad_tokens_multiple", lumina2.detect(sd))

        with self.assertRaisesRegex(ValueError, "not a Z-Image transformer .dim 2304"):
            lumina2.detect({"cap_embedder.1.weight": torch.empty(2304, 1)})


class Lumina2InChannels(Model):
    def test(self):
        self.assertEqual(lumina2.load(self.save(), {}, CPU, torch.float32)[0].in_channels, 16)


class Lumina2Forward(Model):
    def check(self, models, *lengths):
        model, original = models

        x = helper.noise(len(lengths), 16, 8, 12)

        context = [helper.noise(length, 48, seed=1) for length in lengths]

        # NOTE: The pipeline's time goes the other way.
        value, = model(list(x[:, :, None]), torch.full((len(lengths),), 0.25), context)

        sigma = torch.full((1,), 0.75)

        if len(set(lengths)) == 1:
            expected = helper.step(original, x, sigma.expand(len(x)),
                                   cross_attn=torch.stack(context))
        else:
            expected = torch.cat([helper.step(original, latent[None], sigma, cross_attn=text[None])
                                  for latent, text in zip(x, context)])

        self.same(torch.stack(value), -expected.float()[:, :, None])

    def test(self):
        path = self.save()

        for dtype in torch.float32, torch.bfloat16:
            models = helper.models(lumina2, path, dtype)

            self.check(models, 5)
            self.check(models, 40, 40)
            self.check(models, 40, 5)

    def bench(self):
        model, _ = lumina2.load(self.save(), {}, CPU, torch.float32)

        x, context = helper.noise(16, 1, 16, 16), helper.noise(16, 48)

        return torch.inference_mode()(lambda: model([x], torch.zeros(1), [context]))


class Lumina2LoraKeys(Model):
    def test(self):
        model, original = helper.models(lumina2, self.save())

        self.assertEqual(model.lora_keys(), helper.lora_keys(original))

    def bench(self):
        return lumina2.load(self.save(), {}, CPU, torch.float32)[0].lora_keys


class TextEncoderInit(helper.Test):
    def test(self):
        helper.tiny_qwen3(self)

        path = helper.save_clip(self, comfy.text_encoders.z_image.te())

        clip, original = helper.clips(self, lumina2, path, "lumina2", "QWEN3_4B")

        self.same(clip.encode("a cat"), original.encode("a cat"))


class Load(Model):
    def test(self):
        model, unexpected = lumina2.load(self.save(), {"a": 1}, CPU, torch.float32,
                                         compute_dtype=torch.bfloat16)

        self.assertEqual((unexpected, model.config.a, model.dtype), ([], 1, torch.bfloat16))
