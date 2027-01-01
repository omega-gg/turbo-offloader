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

# The tests of offloader/minimax_h3_upscaler.py.

import os

import torch
import torch.nn.functional as F

from safetensors.torch import save_file

import helper

from offloader import minimax_h3_upscaler as upscaler

from comfy import model_management as mm

CONFIG = {"in_channels": 24, "channels": 32, "in_blocks": 3, "out_blocks": 2, "temporal_every": 2,
          "temporal_kernel": 3}


def network(**config):
    model = upscaler.LatentResizer3D(**{**CONFIG, **config}).eval()

    model.load_state_dict(helper.weights(model))

    return model.requires_grad_(False)


class Norm(helper.Test):
    def test(self):
        norm = upscaler._norm(64)

        self.assertEqual((norm.num_groups, norm.num_channels), (32, 64))


class ResBlockEmb3DInit(helper.Test):
    def test(self):
        """The names of the node's file."""
        block = upscaler.ResBlockEmb3D(32, 64, 0.1)

        self.assertEqual({name: tuple(tensor.shape) for name, tensor in block.state_dict().items()
                          if name.endswith("weight")},
                         {"in_layers.0.weight": (32,), "in_layers.2.weight": (32, 32, 3, 3, 3),
                          "emb_layers.1.weight": (64, 64), "out_norm.weight": (32,),
                          "out_layers.2.weight": (32, 32, 3, 3, 3)})


class ResBlockEmb3DForward(helper.Test):
    def test(self):
        block = upscaler.ResBlockEmb3D(32, 64, 0.1).eval().requires_grad_(False)

        sd = helper.weights(block)

        block.load_state_dict(sd)

        x, emb = helper.noise(1, 32, 2, 4, 4), helper.noise(1, 64, seed=1)

        def layer(x, norm, conv, scale=0, shift=0):
            x = F.group_norm(x, 32, sd[norm + ".weight"], sd[norm + ".bias"]) * (1 + scale) + shift

            return F.conv3d(F.silu(x), sd[conv + ".weight"], sd[conv + ".bias"], padding=1)

        scale, shift = F.linear(F.silu(emb), sd["emb_layers.1.weight"],
                                sd["emb_layers.1.bias"])[..., None, None, None].chunk(2, 1)

        expected = layer(layer(x, "in_layers.0", "in_layers.2"), "out_norm", "out_layers.2",
                         scale, shift)

        self.assertLess((block(x, emb) - x - expected).abs().max(), 1e-5)


class TemporalConvInit(helper.Test):
    def test(self):
        block = upscaler.TemporalConv(32, 5)

        self.assertEqual((tuple(block.dwconv.weight.shape), block.dwconv.padding),
                         ((32, 1, 5, 1, 1), (2, 0, 0)))


class TemporalConvForward(helper.Test):
    def test(self):
        """Each pixel only reads itself, in the frames around."""
        block = upscaler.TemporalConv(32, 3).eval().requires_grad_(False)

        block.norm = torch.nn.Identity()

        x = helper.noise(1, 32, 6, 2, 2)

        other = x.clone()

        other[:, :, 0, 0, 0] += 1

        changed = (block(x) != block(other)).any(1)[0]

        self.assertEqual(changed.nonzero().tolist(), [[0, 0, 0], [1, 0, 0]])


class LatentResizer3DInit(helper.Test):
    def test(self):
        model = network()

        self.assertEqual([[type(block).__name__ for block in blocks]
                          for blocks in (model.in_blocks, model.out_blocks)],
                         [["ResBlockEmb3D", "TemporalConv", "ResBlockEmb3D", "ResBlockEmb3D",
                           "TemporalConv"], ["ResBlockEmb3D", "TemporalConv", "ResBlockEmb3D"]])

        self.assertEqual(len(network(temporal_every=0).in_blocks), 3)


class LatentResizer3DForward(helper.Test):
    def test(self):
        """Its blocks in order, the size changed between both halves, told of the scale."""
        model, calls = network(), []

        for name, module in model.named_modules():
            if isinstance(module, (upscaler.ResBlockEmb3D, upscaler.TemporalConv)):
                module.register_forward_hook(
                    lambda module, args, out, name=name: calls.append(
                        (name, tuple(out.shape[2:]), args[1:])))

        x = helper.noise(1, 24, 2, 4, 4)

        value = model(x, 1.5, (2, 6, 8))

        self.assertEqual(value.shape, (1, 24, 2, 6, 8))

        self.assertEqual([call[:2] for call in calls],
                         [("in_blocks.%d" % index, (2, 4, 4)) for index in range(5)]
                         + [("out_blocks.%d" % index, (2, 6, 8)) for index in range(3)])

        self.same(calls[0][2][0], model.embed(torch.tensor([[0.5]])))

    def bench(self):
        model, x = network(), helper.noise(1, 24, 2, 8, 8)

        return lambda: model(x, 2, (2, 16, 16))


class Arch(helper.Test):
    def test(self):
        for config in {}, {"temporal_every": 0, "temporal_kernel": 5}, {"in_blocks": 11}, \
                {"temporal_kernel": 7, "channels": 64}:
            sd = network(**config).state_dict()

            self.assertEqual(upscaler._arch(sd), {**CONFIG, **config})


class File:
    def save(self, names="%s"):
        path = os.path.join(self.folder(), "a.safetensors")

        save_file({names % name: tensor for name, tensor in network().state_dict().items()}, path)

        return path


class LatentUpscalerInit(File, helper.Test):
    def test(self):
        for names in "%s", "upscaler.%s":
            model = upscaler.LatentUpscaler(self.save(names)).model

            self.same(model.state_dict(), network().half().state_dict())

            self.assertFalse(model.training)

        # NOTE: As the node's own checkpoint has it.
        path = os.path.join(self.folder(), "a.pt")

        torch.save({"model": network().state_dict()}, path)

        self.same(upscaler.LatentUpscaler(path).model.state_dict(), network().half().state_dict())

    def bench(self):
        path = self.save()

        return lambda: upscaler.LatentUpscaler(path)


class LatentUpscalerCall(File, helper.Test):
    def test(self):
        scale = upscaler.LatentUpscaler(self.save())

        latent = helper.noise(1, 24, 2, 4, 6)

        value = scale(latent, 192, 96)

        self.assertEqual((value.shape, value.dtype), ((1, 24, 2, 6, 12), torch.float32))

        mean, std = (torch.tensor(values).view(1, -1, 1, 1, 1).half()
                     for values in (upscaler.LATENTS_MEAN, upscaler.LATENTS_STD))

        expected = scale.model((latent.half() - mean) / std, 1.75, (2, 6, 12)) * std + mean

        self.same(value, expected.float())

        self.assertIs(scale(latent, 96, 64), latent)

        for size in (64, 64), (96, 32):
            with self.assertRaisesRegex(ValueError, "only enlarges"):
                scale(latent, *size)

    def test_device(self):
        """It gives its room back, when it fails too."""
        scale, calls = upscaler.LatentUpscaler(self.save()), []

        self.patch(scale.model, "to", lambda device: calls.append(str(device)))
        self.patch(mm, "soft_empty_cache", lambda: calls.append("empty"))

        scale.model.forward = None

        with self.assertRaises(TypeError):
            scale(helper.noise(1, 24, 2, 4, 6), 192, 96)

        self.assertEqual(calls, ["cpu", "cpu", "empty"])

    def test_statistics(self):
        from comfy.ldm.minimax import vae

        self.assertEqual(upscaler.LATENTS_MEAN, vae.LATENTS_MEAN)
        self.assertEqual(upscaler.LATENTS_STD, vae.LATENTS_STD)

    def bench(self):
        scale, latent = upscaler.LatentUpscaler(self.save()), helper.noise(1, 24, 2, 4, 4)

        return lambda: scale(latent, 128, 128)
