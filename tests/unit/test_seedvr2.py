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

# The tests of offloader/seedvr2.py.

import torch

import helper

from offloader import seedvr2

from comfy.ldm.seedvr.model import NaDiT

CPU = torch.device("cpu")

CONFIG = {"image_model": "seedvr2", "vid_dim": 128, "heads": 1, "num_layers": 2, "mm_layers": 1,
          "norm_eps": 1e-5, "mlp_type": "swiglu", "vid_out_norm": True}


class Model(helper.Test):
    def setUp(self):
        self.enterContext(torch.inference_mode())

    def save(self):
        helper.tiny_model(self, seedvr2, CONFIG)

        return helper.save_model(self, NaDiT, **CONFIG)


class Detect(helper.Test):
    def test(self):
        """The settings that ComfyUI reads off the same file: the 3B, the 7B and its sharp one."""
        seven = {"vid_dim": 3072, "heads": 24, "num_layers": 36, "norm_eps": 1e-5, "rope_dim": 64,
                 "rope_type": "rope3d"}

        for config in {"num_layers": 32, "norm_eps": 1e-5, "mlp_type": "swiglu"}, \
                {**seven, "mm_layers": 36, "mlp_type": "normal"}, \
                {**seven, "mm_layers": 10, "mlp_type": "swiglu"}:
            helper.detect(self, seedvr2, NaDiT, **config)

        with self.assertRaisesRegex(ValueError, "not a SeedVR2 3B or 7B transformer"):
            seedvr2.detect({})


class Sampling(helper.Test):
    def test(self):
        config = helper.original("comfy.supported_models").SeedVR2(dict(CONFIG))

        original = helper.original("comfy.model_sampling").ModelSamplingDiscreteFlow(config)

        self.assertEqual((seedvr2.sampling(""), original.shift),
                         ({"multiplier": original.multiplier}, 1.0))


class SeedVR2Forward(Model):
    def test(self):
        path = self.save()

        for dtype in torch.float32, torch.bfloat16:
            model, original = helper.models(seedvr2, path, dtype)

            for frames in 1, 3:
                x = helper.noise(1, 16, frames, 8, 12)

                condition = helper.noise(1, 17, frames, 8, 12, seed=1)

                value, = model(x, torch.tensor([700.0]), condition)

                context = original.diffusion_model.positive_conditioning[None]

                expected = helper.step(original, x, torch.tensor([0.7]), {"cond_or_uncond": [0]},
                                       cross_attn=context, condition=condition)

                self.same(value, expected.float())

    def bench(self):
        model, _ = seedvr2.load(self.save(), {}, CPU, torch.float32)

        x, condition = helper.noise(1, 16, 1, 16, 16), helper.noise(1, 17, 1, 16, 16)

        return torch.inference_mode()(lambda: model(x, torch.ones(1), condition))


class Load(Model):
    def test(self):
        model, unexpected = seedvr2.load(self.save(), {"a": 1}, CPU, torch.float32,
                                         compute_dtype=torch.bfloat16)

        self.assertEqual((unexpected, model.config.a, model.dtype), ([], 1, torch.bfloat16))
