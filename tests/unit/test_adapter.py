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

# The tests of offloader/adapter.py.

import contextlib
import importlib.util
import io
import os
import struct
import sys
import types
import unittest
import wave

from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image
from safetensors.torch import save_file

import helper

from offloader import adapter

import comfy.lora
import comfy.memory_management
import comfy.utils

from comfy import model_management as mm, model_patcher, ops

CPU = torch.device("cpu")


#--------------------------------------------------------------------------------------------------
# Bridge
#--------------------------------------------------------------------------------------------------

class CenteredRMSNorm(torch.nn.Module):
    """A norm of diffusers' own, Krea 2's: its weight is stored around 0."""

    def __init__(self, size):
        super().__init__()

        self.weight = torch.nn.Parameter(torch.zeros(size))

    def forward(self, x):
        return F.rms_norm(x, self.weight.shape, self.weight + 1, 1e-6)


class PlainRMSNorm(torch.nn.Module):
    """A norm of transformers' own, Qwen3's: the same math as torch's."""

    def __init__(self, size, **names):
        super().__init__()

        self.weight = torch.nn.Parameter(torch.ones(size))

        self.__dict__.update(names or {"variance_epsilon": 1e-5})

    def forward(self, x):
        scale = x.pow(2).mean(-1, keepdim=True)

        return self.weight * x * torch.rsqrt(scale + 1e-5)


class Block(torch.nn.Module):
    def __init__(self, size):
        super().__init__()

        self.norm   = PlainRMSNorm(size)
        self.center = CenteredRMSNorm(size)
        self.linear = torch.nn.Linear(size, size)

    def forward(self, x):
        return x + self.linear(self.center(self.norm(x))).tanh()


class Net(torch.nn.Module):
    """What a diffusers model is made of, its weights the same on each run."""

    def __init__(self, size=16, blocks=2):
        super().__init__()

        self.words  = torch.nn.Embedding(8, size)
        self.input  = torch.nn.Linear(size, size)
        self.blocks = torch.nn.ModuleList(Block(size) for _ in range(blocks))
        self.norm   = torch.nn.LayerNorm(size)
        self.token  = torch.nn.Parameter(torch.zeros(size))

        self.register_buffer("scale", torch.ones(size))
        self.register_buffer("index", torch.arange(size))

        with torch.no_grad():
            for index, parameter in enumerate(self.parameters()):
                parameter.copy_(helper.noise(*parameter.shape, seed=index))

        self.requires_grad_(False)

    def forward(self, x, words):
        x = self.input(x) + self.words(words) + self.token

        for block in self.blocks:
            x = block(x)

        return self.norm(x) * self.scale


INPUTS = helper.noise(1, 4, 16), torch.tensor([[1, 2, 3, 4]])

LEAVES = {"words", "input", "norm", "blocks.0.norm", "blocks.0.linear", "blocks.1.norm",
          "blocks.1.linear"}


def leaves(model):
    """The names of the modules that the offloader streams."""
    return {name for name, module in model.named_modules()
            if isinstance(module, ops.CastWeightBiasOp)}


class ComfyClassFor(helper.Test):
    def check(self, module, name):
        for operations in ops.disable_weight_init, ops.manual_cast:
            self.assertIs(adapter._comfy_class_for(module, operations),
                          name and getattr(operations, name))

    def test_leaves(self):
        for module in torch.nn.Linear(1, 1), torch.nn.Conv1d(1, 1, 1), torch.nn.Conv2d(1, 1, 1), \
                torch.nn.Conv3d(1, 1, 1), torch.nn.GroupNorm(1, 1), torch.nn.LayerNorm(1), \
                torch.nn.Embedding(1, 1), torch.nn.RMSNorm(1):
            self.check(module, type(module).__name__)

    def test_custom_norm(self):
        self.check(PlainRMSNorm(1), "RMSNorm")

        norm = PlainRMSNorm(1)
        norm.weight = None

        self.check(norm, None)

    def test_others(self):
        # NOTE: One that is ComfyUI's already stays as it is.
        for module in torch.nn.SiLU(), Net(), ops.manual_cast.Linear(1, 1):
            self.check(module, None)


class PrepRmsnorm(helper.Test):
    def test(self):
        for names, eps in ({"variance_epsilon": 1e-5}, 1e-5), ({"epsilon": 1e-4}, 1e-4), \
                ({"eps": 1e-3}, 1e-3), ({"eps": None, "epsilon": 1e-4}, 1e-4), ({"a": 1}, 1e-6):
            norm = PlainRMSNorm(4, **names)

            adapter._prep_rmsnorm(norm)

            self.assertEqual((norm.normalized_shape, norm.eps, norm.elementwise_affine),
                             ((4,), eps, True))

    def test_kept(self):
        norm = torch.nn.RMSNorm(4, eps=1e-3, elementwise_affine=False)

        adapter._prep_rmsnorm(norm)

        self.assertEqual((norm.eps, norm.elementwise_affine), (1e-3, False))


class RmsnormMatchesFused(helper.Test):
    def check(self, norm, expected):
        weight = norm.weight

        adapter._prep_rmsnorm(norm)

        self.assertIs(adapter._rmsnorm_matches_fused(norm), expected)
        self.assertIs(norm.weight, weight)

    def test(self):
        self.check(PlainRMSNorm(16), True)
        self.check(CenteredRMSNorm(16), False)

    def test_meta(self):
        self.check(PlainRMSNorm(16).to("meta"), True)

    def test_error(self):
        # NOTE: A norm that takes more than its input can't be tried.
        norm = PlainRMSNorm(16)

        norm.forward = lambda x, y: x

        self.check(norm, False)


class PickOperations(helper.Test):
    def test(self):
        cpu = torch.device("cpu")

        self.assertIs(adapter.pick_operations(torch.float32, torch.float32, cpu),
                      ops.disable_weight_init)
        self.assertIs(adapter.pick_operations(torch.bfloat16, torch.float16, cpu),
                      ops.manual_cast)


class ComfyIze(helper.Test):
    def test(self):
        for operations, cast in (None, False), (ops.disable_weight_init, False), \
                (ops.manual_cast, True):
            net = Net()

            expected = net(*INPUTS)

            self.assertEqual(adapter.comfy_ize(net, operations), len(LEAVES))
            self.assertEqual(leaves(net), LEAVES)

            for name in LEAVES:
                leaf = net.get_submodule(name)

                self.assertEqual((leaf.comfy_cast_weights, leaf.weight_function,
                                  leaf.bias_function), (cast, [], []))

            self.assertIsNone(net.words.bias)
            self.assertIsNot(net.input.weight_function, net.norm.weight_function)

            self.assertLess((net(*INPUTS) - expected).abs().max(), 1e-5)

            # NOTE: The second time there is nothing left to do.
            self.assertEqual(adapter.comfy_ize(net, operations), 0)

    def bench(self):
        def call():
            with torch.device("meta"):
                model = torch.nn.ModuleList(Block(64) for _ in range(40))

            adapter.comfy_ize(model)

        return call


class MakePatchable(helper.Test):
    def test_property(self):
        class Model(torch.nn.Module):
            @property
            def device(self):
                return "cpu"

        model = Model()

        self.assertIs(adapter.make_patchable(model), model)

        # NOTE: transformers finds what a model can output by its class's name.
        self.assertEqual(str(type(model)), str(Model))
        self.assertIsInstance(model, Model)

        model.device = "cuda"

        self.assertEqual(model.device, "cuda")

    def test_settable(self):
        model = Net()

        adapter.make_patchable(model)

        self.assertIs(type(model), Net)


class KeepUncastableResident(helper.Test):
    def net(self):
        net = Net()

        adapter.comfy_ize(net)

        return net

    def test_cast(self):
        net = self.net()

        # NOTE: The two centered norms, the token and the scale.
        self.assertEqual(adapter.keep_uncastable_resident(net, CPU, torch.float16)[0], 4)

        self.assertEqual({tensor.dtype for tensor in (net.token, net.scale,
                                                      net.blocks[1].center.weight)},
                         {torch.float16})

        self.assertEqual((net.input.weight.dtype, net.index.dtype), (torch.float32, torch.int64))

        self.assertEqual(adapter.keep_uncastable_resident(net, CPU, torch.float16), (0, 0))

    def test_device(self):
        net = self.net()

        self.assertEqual(adapter.keep_uncastable_resident(net, CPU), (0, 0))

        # NOTE: A device of the same kind as the CPU's: what moves there is counted, and stays.
        self.assertEqual(adapter.keep_uncastable_resident(net, torch.device("cpu", 0)), (5, 384))

        self.assertEqual(net.token.dtype, torch.float32)

    def bench(self):
        net = torch.nn.ModuleList(Block(64) for _ in range(40))

        adapter.comfy_ize(net)

        return lambda: adapter.keep_uncastable_resident(net, CPU)


class ManualCastDtype(helper.Test):
    def test(self):
        self.assertIsNone(adapter.manual_cast_dtype(torch.float32, CPU))

        self.assertEqual(adapter.manual_cast_dtype(torch.bfloat16, CPU), torch.float32)

    def test_no_bf16(self):
        # NOTE: A card that is fast in fp16 only, a Turing one.
        self.patch(mm, "should_use_bf16", lambda *args, **kwargs: False)
        self.patch(mm, "should_use_fp16", lambda *args, **kwargs: True)

        self.assertEqual(adapter.manual_cast_dtype(torch.bfloat16, CPU), torch.float16)
        self.assertIsNone(adapter.manual_cast_dtype(torch.float16, CPU))


class InstallManualCast(helper.Test):
    def net(self, compute, forward=None):
        net = Net().to(torch.bfloat16)

        if forward:
            net.forward = forward

        adapter.comfy_ize(net, ops.manual_cast)
        adapter.keep_uncastable_resident(net, CPU, compute)
        adapter.install_manual_cast(net, compute, torch.bfloat16)

        self.assertEqual(net.manual_cast_dtype, compute)

        return net

    def test(self):
        """Weights in bf16 computed in fp32, as if they were all cast first."""
        expected = Net().to(torch.bfloat16).to(torch.float32)

        adapter.comfy_ize(expected)

        x, words = INPUTS
        x = x.to(torch.bfloat16)

        value = self.net(torch.float32)(x, words=words)

        self.same(value, expected(x.float(), words).to(torch.bfloat16))

    def test_leaf(self):
        # NOTE: A layer given another dtype still computes in the one that was picked.
        net = self.net(torch.float16)

        self.assertEqual(net.input(INPUTS[0]).dtype, torch.float16)
        self.assertEqual(net.input(INPUTS[0].half()).dtype, torch.float16)
        self.assertEqual(net.words(INPUTS[1]).dtype, torch.bfloat16)

    def test_outputs(self):
        x = helper.noise(2)

        for output, expected in (x, torch.bfloat16), ((x, 1), (torch.bfloat16, 1)), \
                (SimpleNamespace(sample=x), torch.bfloat16), ("other", "other"):
            value = self.net(torch.float32, lambda x, output=output: output)(x)

            value = getattr(value, "sample", value)

            if isinstance(value, tuple):
                value = value[0].dtype, value[1]

            self.assertEqual(getattr(value, "dtype", value), expected)

    def test_clamp(self):
        """In fp16 a block that overflows gives the largest value, not a black image."""
        net = Net()

        # NOTE: A block that two lists have is clamped once.
        net.again = torch.nn.ModuleList([net.blocks[0]])

        adapter.install_manual_cast(net, torch.float16, torch.float16)

        self.assertEqual(len(net.blocks[0]._forward_hooks), 1)

        bad = torch.tensor([float("inf"), float("-inf"), float("nan"), 1]).half()

        for block in net.blocks:
            block.forward = lambda x: x

            self.assertEqual(block(bad).tolist(), [65504, -65504, 0, 1])
            self.assertIs(block(None), None)

        for block in self.net(torch.float32).blocks:
            self.assertEqual(len(block._forward_hooks), 0)

    def bench(self):
        net = self.net(torch.float32)

        x = INPUTS[0].to(torch.bfloat16)

        return lambda: net(x, INPUTS[1])


class BuildPatcher(helper.Test):
    def test(self):
        net = Net()

        patcher = adapter.build_patcher(net, size=100)

        self.assertIs(patcher.model, net)
        self.assertEqual((patcher.load_device, patcher.offload_device), (CPU, CPU))
        self.assertEqual((type(patcher), patcher.model_size()), (model_patcher.ModelPatcher, 100))

        device = torch.device("meta")

        patcher = adapter.build_patcher(net, load_device=device, offload_device=device)

        self.assertEqual((patcher.load_device, patcher.offload_device), (device, device))
        self.assertEqual(patcher.model_size(), mm.module_size(net))

    def test_streamed(self):
        """A model with no room on the device gives the same result as one that fits: each of its
        leaves goes through ComfyUI's cast."""
        results = []

        for budget, streamed in (1 << 20, set()), (1, LEAVES):
            net = Net()

            adapter.comfy_ize(net)
            adapter.build_patcher(net).load(CPU, lowvram_model_memory=budget)

            self.assertEqual({name for name in LEAVES
                              if net.get_submodule(name).comfy_cast_weights}, streamed)

            self.assertEqual(net.model_lowvram, bool(streamed))

            results.append(net(*INPUTS))

        self.same(*results)

    def bench(self):
        """One step of a model that doesn't fit, our share of it."""
        net = Net(256, 8)

        adapter.comfy_ize(net)
        adapter.build_patcher(net).load(CPU, lowvram_model_memory=1)

        x, words = helper.noise(1, 64, 256), torch.zeros(1, 64, dtype=torch.int64)

        return lambda: net(x, words)


#--------------------------------------------------------------------------------------------------
# VBAR
#--------------------------------------------------------------------------------------------------

class EnableVbar(helper.Test):
    def enable(self, device, **control):
        """What enable_vbar returns, and the devices it prepares."""
        self.devices = []

        import comfy_aimdo.control

        for name, value in {"devctxs": [], "init_device": self.devices.append, **control}.items():
            self.patch(comfy_aimdo.control, name, value)

        self.patch(model_patcher, "CoreModelPatcher", model_patcher.ModelPatcher)
        self.patch(comfy.memory_management, "aimdo_enabled", False)

        enabled = adapter.enable_vbar(device)

        self.assertIs(comfy.memory_management.aimdo_enabled, enabled)
        self.assertIs(model_patcher.CoreModelPatcher,
                      model_patcher.ModelPatcherDynamic if enabled else model_patcher.ModelPatcher)

        return enabled, self.devices

    def test(self):
        self.assertEqual(self.enable("cuda"), (True, [0]))
        self.assertEqual(self.enable("CUDA:1"), (True, [1]))
        self.assertEqual(self.enable(torch.device("cuda", 1), devctxs=[1]), (True, []))

    def test_off(self):
        for device in "cpu", "mps":
            self.assertEqual(self.enable(device), (False, []))

        self.assertEqual(self.enable("cuda", init_device=None), (False, []))


class InstallPinRollbackGuard(helper.Test):
    def guard(self, error):
        """ComfyUI's pin_memory, guarded, that fails with the error."""
        from comfy import pinned_memory

        def pin_memory(module, subset, size):
            if error:
                raise RuntimeError(error)

            return subset, size

        self.patch(pinned_memory, "pin_memory", pin_memory)
        self.patch(pinned_memory, "_steal_pin", lambda *args: args)
        self.patch(pinned_memory, "_turbo_pin_rollback_guard", False)

        adapter.install_pin_rollback_guard()

        guarded = pinned_memory.pin_memory

        adapter.install_pin_rollback_guard()

        self.assertIs(pinned_memory.pin_memory, guarded)

        return guarded

    def module(self):
        """A layer, with the counter and the buckets of its pins."""
        module = torch.nn.Linear(16, 16)

        module._pin_state = {"weights": (None, "stack", None, None, [3], "buckets")}

        return module

    def test(self):
        self.assertEqual(self.guard(None)("module", size=8), ("weights", 8))

        with self.assertRaisesRegex(RuntimeError, "other"):
            self.guard("other")("module")

    def test_steal(self):
        from comfy.memory_management import vram_aligned_size

        module = self.module()

        pin = self.guard("HostBuffer.truncate failed")

        size     = vram_aligned_size([module.weight, module.bias])
        priority = comfy.utils.bit_reverse_range(3, 16)

        expected = module, "stack", "buckets", size, priority, "weights"

        # NOTE: It counts once, as pin_memory does.
        for _ in range(2):
            self.assertEqual(pin(module), expected)

            self.assertEqual(module._pin_state["weights"][4], [4])

        self.assertEqual(pin(module, size=8)[3], 8)


#--------------------------------------------------------------------------------------------------
# Streaming
#--------------------------------------------------------------------------------------------------

class Reads:
    """The tensors that ComfyUI reads from files during a test. They are still on the disk, so a
    model has to take them as they are."""

    def __init__(self, test):
        self.test    = test
        self.tensors = []

        load = comfy.utils.load_torch_file

        def load_torch_file(*args, **kwargs):
            result = load(*args, **kwargs)

            self.tensors += (result[0] if isinstance(result, tuple) else result).values()

            return result

        test.patch(comfy.utils, "load_torch_file", load_torch_file)

    def check(self, model, kept=True):
        """Whether the weights of the model are these tensors."""
        pointers = {tensor.data_ptr() for tensor in self.tensors}

        self.test.assertEqual({tensor.data_ptr() in pointers
                               for tensor in model.state_dict().values()}, {kept})


class Diffusers(Net):
    """Net as diffusers loads a model of its own."""

    _keep_in_fp32_modules = ["center"]

    load_config = staticmethod(lambda folder: 16)

    from_config = classmethod(lambda cls, config: cls(config))


class Shards(helper.Test):
    def test(self):
        folder = self.folder()

        for name in "b.safetensors", "a.safetensors", "config.json":
            helper.write(folder, name)

        names = ["a.safetensors", "b.safetensors"]

        self.assertEqual(adapter._shards(folder), [os.path.join(folder, name) for name in names])

        # NOTE: The index has the last word.
        helper.write(folder, "diffusion_pytorch_model.safetensors.index.json",
                     '{"weight_map": {"x": "b.safetensors", "y": "b.safetensors"}}')

        self.assertEqual(adapter._shards(folder), [os.path.join(folder, "b.safetensors")])


class MatchBySuffix(helper.Test):
    def match(self, *names, tensor=torch.zeros(2)):
        return adapter._match_by_suffix("model.language.layers.0.weight", tensor,
                                        {((2,), torch.float32): list(names)})

    def test(self):
        self.assertEqual(self.match("other"), "other")
        self.assertEqual(self.match("model.layers.0.weight", "model.layers.1.weight"),
                         "model.layers.0.weight")
        self.assertEqual(self.match("weight", "0.weight"), "0.weight")

    def test_none(self):
        self.assertIsNone(self.match())
        self.assertIsNone(self.match("a.0.weight", "b.0.weight"))
        self.assertIsNone(self.match("weight", tensor=torch.zeros(3)))
        self.assertIsNone(self.match("weight", tensor=torch.zeros(2).half()))


class AssignSd(helper.Test):
    def test(self):
        net, sd = Net(), dict(Net().state_dict())

        sd["extra"] = torch.zeros(3)

        # NOTE: The file doesn't have to hold everything.
        sd.pop("index")

        self.assertEqual(adapter._assign_sd(net, sd), ["extra"])

        # NOTE: The tensors themselves, not a copy: they can be on the disk.
        for name in "blocks.1.linear.weight", "token", "scale":
            owner, _, attribute = name.rpartition(".")

            value = getattr(net.get_submodule(owner), attribute)

            self.assertEqual(value.data_ptr(), sd[name].data_ptr(), name)

    def test_renamed(self):
        """Names that have another prefix in the file, a part of them."""
        net = Net().to("meta")

        sd = {name if name == "token" else "model." + name: tensor
              for name, tensor in Net().state_dict().items()}

        sd["model.blocks.7.norm.other"] = torch.zeros(16)

        self.assertEqual(adapter._assign_sd(net, sd), ["model.blocks.7.norm.other"])

        self.same(net.state_dict(), Net().state_dict())

    def bench(self):
        net, sd = Net(4, 60), {"model." + name: tensor for name, tensor in
                               Net(4, 60).state_dict().items()}

        return lambda: adapter._assign_sd(net, sd)


class CpuFitsFullLoad(helper.Test):
    def test(self):
        folder = self.folder()

        helper.write(folder, "text_encoder/a.safetensors", "1" * 30)
        helper.write(folder, "other/b.safetensors", "1" * 55)

        for total, transformer, fits in (70, "transformer", False), (71, "transformer", True), \
                (200, "other", True), (199, "other", False):
            self.patch(mm, "get_total_memory", lambda device: total)

            self.assertIs(adapter.cpu_fits_full_load(folder, transformer), fits)


class AssignStreamedWeights(helper.Test):
    def save(self):
        """The folder of a model, its weights in two files."""
        folder = self.folder()

        weights = list(Net().state_dict().items())

        for name, part in ("a", weights[:5]), ("b", weights[5:]):
            save_file(dict(part), os.path.join(folder, name + ".safetensors"))

        return folder

    def test(self):
        folder, net, reads = self.save(), Net().to("meta"), Reads(self)

        self.assertEqual(adapter.assign_streamed_weights(net, folder), [])

        reads.check(net)

        self.same(net.state_dict(), Net().state_dict())

        self.assertEqual(net._offloader_files, [os.path.join(folder, name + ".safetensors")
                                                for name in "ab"])

    def test_tied(self):
        net = Net()

        net.tie_weights = lambda: setattr(net, "tied", net.words.weight)

        adapter.assign_streamed_weights(net, self.save())

        self.assertIs(net.tied, net.words.weight)

    def bench(self):
        folder, net = self.save(), Net()

        return lambda: adapter.assign_streamed_weights(net, folder)


class LoadStreamed(helper.Test):
    def save(self, size=16, blocks=2):
        folder = self.folder()

        save_file(Diffusers(size, blocks).state_dict(), os.path.join(folder, "a.safetensors"))

        return folder

    def test(self):
        reads = Reads(self)

        net, missing = adapter.load_streamed(Diffusers, self.save(), torch.float32)

        self.assertEqual((missing, leaves(net)), ([], LEAVES))

        reads.check(net)

        expected = Net()

        adapter.comfy_ize(expected)

        self.same(net(*INPUTS), expected(*INPUTS))

    def test_dtype(self):
        """What the file doesn't have is in the dtype, but for what the model keeps in fp32."""
        class Model(Diffusers):
            def __init__(self, size):
                super().__init__(size)

                self.count = torch.nn.Parameter(torch.zeros(1, dtype=torch.int64), False)

        folder = self.folder()

        save_file({"token": torch.zeros(16)}, os.path.join(folder, "a.safetensors"))

        net, _ = adapter.load_streamed(Model, folder, torch.bfloat16, ops.manual_cast)

        self.assertIsInstance(net.input, ops.manual_cast.Linear)

        self.assertEqual([tensor.dtype for tensor in (net.input.weight, net.scale, net.index,
                                                      net.count, net.blocks[0].center.weight,
                                                      net.token)],
                         [torch.bfloat16, torch.bfloat16, torch.int64, torch.int64, torch.float32,
                          torch.float32])

        self.assertFalse(net.input.weight.requires_grad)

    def bench(self):
        """A model of 2 MB, which the memory never holds."""
        folder = self.save(256, 8)

        class Model(Diffusers):
            load_config = staticmethod(lambda folder: 256)
            from_config = classmethod(lambda cls, config: cls(config, 8))

        return lambda: adapter.load_streamed(Model, folder, torch.float32)


class AsFiles(helper.Test):
    def test(self):
        self.assertEqual(adapter.as_files("a"), ["a"])
        self.assertEqual(adapter.as_files(("a", "b")), ["a", "b"])

        files = ["a"]

        self.assertIsNot(adapter.as_files(files), files)


class MixedPrecisionOperations(helper.Test):
    def test(self):
        operations = adapter.mixed_precision_operations(torch.bfloat16, CPU, {"mixed_ops": True})

        self.assertEqual(operations._compute_dtype, torch.bfloat16)
        self.assertEqual(operations._disabled, ops.get_disabled_quant_formats(CPU))


class LazyLayers(helper.Test):
    def test(self):
        memory = comfy.memory_management

        for enabled, on, expected in (False, True, True), (False, False, False), \
                (True, False, True):
            self.patch(memory, "aimdo_enabled", enabled)

            with self.assertRaises(KeyError), adapter.lazy_layers(on):
                self.assertIs(memory.aimdo_enabled, expected)

                raise KeyError

            self.assertIs(memory.aimdo_enabled, enabled)


class Small(torch.nn.Module):
    """A model as ComfyUI writes its own: its layers from the operations it is given."""

    def __init__(self, operations, dtype=None):
        super().__init__()

        self.a = operations.Linear(64, 64, dtype=dtype)
        self.b = operations.Linear(64, 64, bias=False, dtype=dtype)

    def forward(self, x):
        return self.b(self.a(x))


class LoadComfySingleFile(helper.Test):
    sd = {"a.weight": helper.noise(64, 64), "a.bias": helper.noise(64),
          "b.weight": helper.noise(64, 64, seed=1)}

    def load(self, sd, dtype, compute=None, **options):
        """A model loaded from the file of sd, or from one file per sd of a list."""
        folder = self.folder()

        self.files = [os.path.join(folder, "%d.safetensors" % index) for index in range(len(sd))]

        for path, part in zip(self.files, sd):
            save_file(part, path)

        def build(sd, operations):
            return Small(operations, dtype)

        model, unexpected = adapter.load_comfy_single_file(
            build, self.files if len(sd) > 1 else self.files[0], CPU, dtype, compute, **options)

        self.assertEqual(model._offloader_files, self.files)
        self.assertFalse(model.training or model.a.weight.requires_grad)

        return model, unexpected

    def test_assign(self):
        """The tensors stay in the file with a dynamic patcher, or when it has the same dtype."""
        for dtype, options in (torch.float32, {"dynamic": False}), (torch.bfloat16, {}):
            reads = Reads(self)

            model, unexpected = self.load([self.sd], dtype, torch.float32, **options)

            self.assertEqual(unexpected, [])

            self.same(model.state_dict(), self.sd)

            reads.check(model)

        self.assertIsInstance(model.a, ops.manual_cast.Linear)

        # NOTE: What the patcher casts it to when it loads it.
        self.assertEqual(model.a.weight_comfy_model_dtype, torch.bfloat16)

    def test_copy(self):
        reads = Reads(self)

        model, _ = self.load([self.sd], torch.bfloat16, dynamic=False)

        reads.check(model, False)

        self.same(model.state_dict(), {name: tensor.to(torch.bfloat16)
                                       for name, tensor in self.sd.items()})

        self.assertFalse(isinstance(model.a, ops.manual_cast.Linear))

    def test_shards(self):
        parts = [{name: self.sd[name]} for name in self.sd]

        parts[0]["extra"] = torch.zeros(1)

        model, unexpected = self.load(parts, torch.float32)

        self.same(model.state_dict(), self.sd)
        self.assertEqual(unexpected, ["extra"])

    def test_process(self):
        def process(sd):
            return {name.removeprefix("model."): tensor for name, tensor in sd.items()}

        model, _ = self.load([{"model." + name: tensor for name, tensor in self.sd.items()}],
                             torch.float32, process=process)

        self.same(model.state_dict(), self.sd)

    def test_quantized(self):
        """A file in fp8, each weight with its scale."""
        scale = 0.01

        sd = dict(self.sd, scaled_fp8=torch.zeros(0, dtype=torch.float8_e4m3fn))

        for name in "a", "b":
            sd[name + ".weight"] = (sd[name + ".weight"] / scale).to(torch.float8_e4m3fn)
            sd[name + ".scale_weight"] = torch.tensor(scale)

        model, _ = self.load([sd], torch.float32)

        x = helper.noise(2, 64)

        expected, _ = self.load([dict(self.sd, **{
            name + ".weight": sd[name + ".weight"].float() * scale for name in "ab"})],
            torch.float32)

        self.assertLess((model(x) - expected(x)).abs().max(), 1e-4)

    def bench(self):
        # NOTE: The weights of a dynamic patcher's model stay in the file.
        return lambda: self.load([self.sd], torch.bfloat16)


class CountBlocks(helper.Test):
    def test(self):
        original = helper.original("comfy.model_detection").count_blocks

        keys = ["blocks.0.a", "blocks.1.a", "blocks.1.b", "blocks.3.a"]

        for prefix, count in ("blocks.{}.", 2), ("layers.{}.", 0):
            self.assertEqual(adapter.count_blocks(keys, prefix), count)
            self.assertEqual(original(keys, prefix), count)


class LlamaDetect(helper.Test):
    def test(self):
        original = helper.original("comfy.text_encoders.hunyuan_video").llama_detect

        norm, layer = "model.norm.weight", "model.layers.0.input_layernorm.weight"

        half, full = torch.zeros(1).half(), torch.zeros(1)

        for sd, expected in ({}, {}), ({layer: half}, {"dtype_llama": torch.float16}), \
                ({layer: half, norm: full}, {"dtype_llama": torch.float32}), \
                ({"model.a.comfy_quant": full},
                 {"llama_quantization_metadata": {"mixed_ops": True}}):
            for prefix in "", "text.":
                sd = {prefix + name: tensor for name, tensor in sd.items()}

                self.assertEqual(adapter.llama_detect(sd, prefix), expected)
                self.assertEqual(original(sd, prefix), expected)


class LoadClipSd(helper.Test):
    def test(self):
        folder = self.folder()

        paths = [os.path.join(folder, name) for name in ("a.safetensors", "b.safetensors")]

        save_file({"lm_head.weight": torch.ones(2), "scaled_fp8": torch.zeros(0),
                   "a.scale_weight": torch.ones(1)}, paths[0])
        save_file({"b": torch.ones(2)}, paths[1])

        self.assertEqual(set(adapter.load_clip_sd(paths)),
                         {"model.lm_head.weight", "a.weight_scale", "a.comfy_quant", "b"})

        self.assertEqual(set(adapter.load_clip_sd(paths[1])), {"b"})


class Qwen3vlSd(helper.Test):
    def test(self):
        sd = {"model.language_model.a": 1, "model.visual.b": 2, "lm_head.c": 3, "d": 4}

        self.assertEqual(adapter.qwen3vl_sd(sd),
                         {"model.a": 1, "visual.b": 2, "model.lm_head.c": 3, "d": 4})


#--------------------------------------------------------------------------------------------------
# Media
#--------------------------------------------------------------------------------------------------

def picture(width=32, height=24, mode="RGB", seed=0):
    random = np.random.default_rng(seed)

    shape = (height, width, len(mode)) if len(mode) > 1 else (height, width)

    return Image.fromarray(random.integers(0, 256, shape, np.uint8), mode)


class LoadImage(helper.Test):
    def test(self):
        """As the LoadImage node of ComfyUI, from a file."""
        original = helper.original("nodes")

        path = os.path.join(self.folder(), "a.png")

        self.patch(original.folder_paths, "get_annotated_filepath", lambda name: path)

        turned = Image.Exif()
        turned[0x0112] = 6

        for mode, exif in ("RGB", None), ("RGBA", None), ("RGB", turned):
            picture(mode=mode).save(path, **{"exif": exif} if exif else {})

            with Image.open(path) as image:
                value = adapter.load_image(image)

            self.same(value, original.LoadImage().load_image("a.png")[0])

        self.assertEqual(value.shape, (1, 32, 24, 3))

    def test_gray(self):
        image = picture(mode="L")

        expected = torch.from_numpy(np.array(image)).float() / 255

        self.same(adapter.load_image(image), expected[None, ..., None].expand(-1, -1, -1, 3))

    def bench(self):
        image = picture(512, 512)

        return lambda: adapter.load_image(image)


class LoadAudio(helper.Test):
    def test(self):
        for codec, scale in ("pcm_s16le", 1 << 15), ("pcm_s32le", 1 << 31), ("pcm_f32le", 1):
            for channels in 1, 2:
                path, sound = helper.save_audio(self.folder(), codec, channels)

                audio = adapter.load_audio(path)

                self.assertEqual(audio["sample_rate"], 8000)
                self.same(audio["waveform"], torch.from_numpy(sound.T.copy()).float()[None]
                          / scale)

    def test_errors(self):
        with self.assertRaisesRegex(ValueError, "Unsupported wav dtype: torch.uint8"):
            adapter.load_audio(helper.save_audio(self.folder(), "pcm_u8")[0])

        path = os.path.join(self.folder(), "a.wav")

        with wave.open(path, "wb") as f:
            f.setparams((2, 2, 8000, 0, "NONE", ""))

        with self.assertRaisesRegex(ValueError, "No audio frames decoded"):
            adapter.load_audio(path)

        with self.assertRaisesRegex(ValueError, "No audio stream"):
            adapter.load_audio(helper.save_video(self.folder()))

    def bench(self):
        path, _ = helper.save_audio(self.folder(), samples=80000)

        return lambda: adapter.load_audio(path)


class LoadVideo(helper.Test):
    def test(self):
        original = helper.original("comfy_api.latest").InputImpl.VideoFromFile

        path = helper.save_video(self.folder(), 5, "mjpeg", "yuvj420p")

        self.same(adapter.load_video(path), original(path).get_components().images)

        # NOTE: ComfyUI decodes the others in floats, we don't: the edges of a color differ.
        path = helper.save_video(self.folder(), 5)

        value, expected = adapter.load_video(path), original(path).get_components().images

        self.assertLess((value - expected).abs().mean(), 0.03)

        # NOTE: The file is read up to the last frame that is asked for.
        self.assertEqual(adapter.load_video(path, 2).shape, (2, 48, 64, 3))

    def test_empty(self):
        with self.assertRaisesRegex(ValueError, "No video frames"):
            adapter.load_video(helper.save_video(self.folder()), 0)

    def turn(self, *turns):
        """The frames that ComfyUI gives, for each of these (a, b, c, d) written in the file."""
        original = helper.original("comfy_api.latest").InputImpl.VideoFromFile

        path = helper.save_video(self.folder(), 2, "mjpeg", "yuvj420p")

        def matrix(a, b, c, d):
            return struct.pack(">9i", a << 16, b << 16, 0, c << 16, d << 16, 0, 0, 0, 1 << 30)

        with open(path, "rb") as f:
            data = f.read()

        for turn in turns:
            with open(path, "wb") as f:
                # NOTE: The file has two, of the movie and of its track, which add up.
                f.write(data.replace(matrix(1, 0, 0, 1), matrix(*turn), 1))

            self.same(adapter.load_video(path), original(path).get_components().images)

    def test_rotation(self):
        """A phone's video comes upright: 90, 180 and 270 degrees."""
        self.turn((0, 1, -1, 0), (-1, 0, 0, -1), (0, -1, 1, 0))

    # NOTE: PyAV gives the rotation only, a mirrored video is rare.
    @unittest.expectedFailure
    def test_mirror(self):
        self.turn((-1, 0, 0, 1))

    def bench(self):
        path = helper.save_video(self.folder(), frames=20)

        return lambda: adapter.load_video(path, 10)


#--------------------------------------------------------------------------------------------------
# CLIP
#--------------------------------------------------------------------------------------------------

class Encoder:
    """Z-Image's text encoder, a tiny one of random weights, and ComfyUI's original of it."""

    def files(self, dtype=torch.float32, model_dtype=None):
        """The clip and the tokenizer of ComfyUI, and the weights in the dtype."""
        from comfy.text_encoders import z_image

        helper.tiny_qwen3(self)

        clip = z_image.te(model_dtype or dtype)

        return clip, z_image.ZImageTokenizer, helper.weights(clip().qwen3_4b.transformer, dtype)

    def original(self, clip, tokenizer, sd):
        target = SimpleNamespace(params={}, clip=clip, tokenizer=tokenizer)

        return helper.original("comfy.sd").CLIP(target, state_dict=[sd])

    def both(self):
        files = self.files()

        return adapter.CLIP(*files), self.original(*files)


class CLIPInit(Encoder, helper.Test):
    def test(self):
        for dtype, model_dtype, assign in (torch.float32, None, True), \
                (torch.bfloat16, None, True), (torch.bfloat16, torch.float32, False):
            files = self.files(dtype, model_dtype)

            clip = adapter.CLIP(*files)

            self.assertIs(clip._assign, assign)
            self.assertTrue(clip.patcher.is_clip)

            self.assertEqual(clip.cond_stage_model.dtypes, {model_dtype or dtype})

            # NOTE: The weights of a file in the model's dtype are not copied.
            weight = clip.cond_stage_model.qwen3_4b.transformer.model.norm.weight

            self.assertEqual(weight.data_ptr() == files[2]["model.norm.weight"].data_ptr(), assign)

            self.same(clip.encode("a cat"), self.original(*files).encode("a cat"))

    def test_dtype(self):
        clip, tokenizer, sd = self.files()

        self.patch(mm, "text_encoder_dtype", lambda device: torch.bfloat16)

        for dtype, expected in (None, torch.bfloat16), (torch.float16, torch.float16):
            dtypes = []

            def record(dtype, clip=clip, **params):
                dtypes.append(dtype)

                return clip(**params)

            adapter.CLIP(record, tokenizer, sd, dtype)

            self.assertEqual(dtypes, [expected])

    def test_device(self):
        """A device that can't run the model's dtype leaves it where it is stored."""
        offload = torch.device("cpu", 0)

        self.patch(mm, "text_encoder_offload_device", lambda: offload)

        for supported, initial, device in (True, offload, CPU), (False, offload, offload), \
                (False, CPU, offload):
            self.patch(mm, "supports_cast", lambda device, dtype: supported)
            self.patch(mm, "text_encoder_initial_device", lambda *args: initial)

            loaded = []

            self.patch(mm, "load_models_gpu", lambda models, **options: loaded.append(options))

            clip = adapter.CLIP(*self.files(torch.bfloat16, torch.float32))

            self.assertEqual((clip.patcher.load_device, clip.patcher.offload_device),
                             (device, offload))

            # NOTE: Only a model that is made on the device is loaded at once.
            self.assertEqual(loaded, [{"force_full_load": True}] if initial == device else [])

    def test_patcher(self):
        class Dynamic(model_patcher.ModelPatcher):
            pass

        self.patch(model_patcher, "CoreModelPatcher", Dynamic)

        clip, tokenizer, sd = self.files()

        self.assertIs(type(adapter.CLIP(clip, tokenizer, sd).patcher), Dynamic)

        clip.disable_offload = True

        self.assertIs(type(adapter.CLIP(clip, tokenizer, sd).patcher), model_patcher.ModelPatcher)

    def bench(self):
        files = self.files()

        return lambda: adapter.CLIP(*files)


class CLIPTokenize(Encoder, helper.Test):
    def test(self):
        clip, original = self.both()

        for text in "", "a cat", "(a:1.2) c\u00e0t \U0001F408":
            self.assertEqual(clip.tokenize(text), original.tokenize(text))

        self.assertEqual(clip.tokenize("a", thinking=False),
                         original.tokenize("a", thinking=False))

    def bench(self):
        clip = adapter.CLIP(*self.files())

        return lambda: clip.tokenize("a cat on a chair " * 20)


class CLIPEncode(Encoder, helper.Test):
    def test(self):
        clip, original = self.both()

        for text in "", "a cat":
            self.same(clip.encode(text), original.encode(text))

    def bench(self):
        clip = adapter.CLIP(*self.files())

        return lambda: clip.encode("a cat on a chair " * 20)


class CLIPEncodeFromTokens(Encoder, helper.Test):
    def test(self):
        clip, original = self.both()

        tokens = clip.tokenize("a cat")

        expected = original.encode_from_tokens_scheduled(tokens)[0]

        cond, extra = clip.encode_from_tokens(tokens)

        self.same(cond, expected[0])
        self.same(extra, {name: value for name, value in expected[1].items()
                          if name != "pooled_output"})

    def test_no_extra(self):
        clip = adapter.CLIP(*self.files())

        clip.cond_stage_model.encode_token_weights = lambda tokens: (tokens, None)

        self.assertEqual(clip.encode_from_tokens("a"), ("a", {}))

        self.assertEqual(clip.cond_stage_model.qwen3_4b.execution_device, CPU)


class CLIPLoadSd(Encoder, helper.Test):
    def test(self):
        clip = adapter.CLIP(*self.files())

        sd = helper.weights(clip.cond_stage_model.qwen3_4b.transformer)

        for dynamic, assign, kept in (False, False, False), (True, False, True), \
                (False, True, True):
            self.patch(clip.patcher, "is_dynamic", lambda: dynamic)

            clip._assign = assign

            # NOTE: What ComfyUI says of a file: the names that are missing, or in excess.
            missing, unexpected = clip.load_sd(dict(sd, extra=torch.zeros(1)))

            self.assertEqual((missing, unexpected), ([], ["extra"]))

            self.assertEqual({module.can_assign_sd for module in clip.cond_stage_model.modules()},
                             {kept})

            weight = clip.cond_stage_model.qwen3_4b.transformer.model.norm.weight

            self.assertEqual(weight.data_ptr() == sd["model.norm.weight"].data_ptr(), kept)


class CLIPLoadModel(Encoder, helper.Test):
    def test(self):
        clip = adapter.CLIP(*self.files())

        loaded = []

        self.patch(mm, "load_models_gpu", lambda models, **options: loaded.append((models,
                                                                                   options)))

        self.assertIs(clip.load_model(), clip.patcher)

        # NOTE: Some models tell what they need for these tokens.
        clip.cond_stage_model.memory_estimation_function = lambda tokens, device: (tokens, device)

        clip.load_model("tokens")

        self.assertEqual(loaded, [([clip.patcher], {"memory_required": 0}),
                                  ([clip.patcher], {"memory_required": ("tokens", CPU)})])


#--------------------------------------------------------------------------------------------------
# BaseModel
#--------------------------------------------------------------------------------------------------

def base_model(dtype=torch.float32, **config):
    return adapter.BaseModel(Small(ops.manual_cast, dtype), config, dtype)


class Patcher:
    """What a model reads off its patcher during a run."""

    def __init__(self, dynamic):
        self.is_dynamic = lambda: dynamic


class IdGrids(helper.Test):
    def grid(self, number, height, width, scale=1.0):
        rows = torch.cartesian_prod(torch.arange(height), torch.arange(width)) * scale

        ids = torch.zeros(len(rows), 4)

        ids[:, 0], ids[:, 1:3] = number, rows

        return ids

    def test(self):
        for scale in 1.0, 0.5:
            ids = torch.cat([self.grid(index, *size, scale)
                             for index, size in enumerate([(2, 3), (1, 1), (4, 2)])])

            self.assertEqual(adapter.id_grids(ids, 0, scale), [(2, 3), (1, 1), (4, 2)])

        self.assertEqual(adapter.id_grids(ids[:0], 0), [])

    def bench(self):
        ids = torch.cat([self.grid(index, 64, 64) for index in range(3)])

        return lambda: adapter.id_grids(ids, 0)


class BaseModelInit(helper.Test):
    def test(self):
        model = base_model(torch.bfloat16, in_channels=16)

        self.assertEqual((model.config.in_channels, model.device, model.current_patcher),
                         (16, None, None))

        self.assertIsInstance(model.diffusion_model, Small)


class BaseModelPrepareSampling(helper.Test):
    def test(self):
        """The same estimate as ComfyUI's, for the latent alone and for the two conds."""
        original = helper.original("comfy.model_base").BaseModel.memory_required

        loaded = []

        self.patch(mm, "load_models_gpu", lambda models, **options: loaded.append((models,
                                                                                   options)))

        model = base_model(torch.bfloat16)

        for factor, patcher in (None, "patcher"), (2.8, None):
            model.memory_usage_factor = factor
            model.current_patcher     = patcher

            model.prepare_sampling((1, 16, 128, 128))

        self.assertEqual(loaded, [])

        model.memory_usage_factor = 2.8
        model.current_patcher     = "patcher"

        other = SimpleNamespace(memory_usage_factor=2.8, memory_usage_factor_conds=(),
                                get_dtype_inference=lambda: torch.bfloat16)

        for flash in True, False:
            self.patch(mm, "pytorch_attention_flash_attention", lambda: flash)

            for shape in (1, 16, 128, 96), (2, 16, 5, 64, 64):
                loaded.clear()

                model.prepare_sampling(shape)

                (models, options), = loaded

                self.assertEqual(models, ["patcher"])

                for name, batch in ("minimum_memory_required", 1), ("memory_required", 2):
                    expected = original(other, (shape[0] * batch, *shape[1:]))

                    self.assertAlmostEqual(options[name] / expected, 1)


class BaseModelLoad(helper.Test):
    def test(self):
        path = os.path.join(self.folder(), "a.safetensors")

        save_file(dict(LoadComfySingleFile.sd, extra=torch.zeros(1)), path)

        def build(sd, operations):
            return Small(operations, torch.bfloat16)

        for compute in None, torch.float32:
            model, unexpected = adapter.BaseModel.load(build, path, {"a": 1}, CPU, torch.bfloat16,
                                                       compute)

            self.assertEqual((unexpected, model.config.a, model._offloader_files),
                             (["extra"], 1, [path]))

            self.assertEqual(model.dtype, compute or torch.bfloat16)


class BaseModelAttention(helper.Test):
    def test(self):
        from torch.nn.attention import SDPBackend

        priority = [SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION]

        self.patch(ops, "SDPA_BACKEND_PRIORITY", list(priority))

        model = base_model()

        with model.attention():
            self.assertEqual(ops.SDPA_BACKEND_PRIORITY, priority)

        with self.assertRaises(KeyError), model.attention("cudnn"):
            self.assertEqual(ops.SDPA_BACKEND_PRIORITY[0], SDPBackend.CUDNN_ATTENTION)
            self.assertEqual(len(ops.SDPA_BACKEND_PRIORITY), 4)

            raise KeyError

        self.assertEqual(ops.SDPA_BACKEND_PRIORITY, priority)

        # NOTE: Without a GPU there is no priority to change.
        self.patch(ops, "SDPA_BACKEND_PRIORITY", None)

        with model.attention("cudnn"):
            self.assertIsNone(ops.SDPA_BACKEND_PRIORITY)


class BaseModelDtype(helper.Test):
    def test(self):
        self.assertEqual(base_model(torch.bfloat16).dtype, torch.bfloat16)


class BaseModelGetDtype(helper.Test):
    def test(self):
        self.assertEqual(base_model(torch.bfloat16).get_dtype(), torch.bfloat16)


class BaseModelCacheContext(helper.Test):
    def test(self):
        with base_model().cache_context("cond", other=1) as value:
            self.assertIsNone(value)


class BaseModelTransformerOptions(helper.Test):
    def test(self):
        model = base_model()

        for patcher, dynamic in (None, False), (Patcher(False), False), (Patcher(True), True):
            model.current_patcher = patcher

            self.assertEqual(model.transformer_options(), {"prefetch_dynamic_vbars": dynamic})


class BaseModelLoraKeys(helper.Test):
    def test(self):
        helper.original("comfy.model_base")

        model = base_model()

        model.model_config = SimpleNamespace(unet_config={})

        self.assertEqual(model.lora_keys(), helper.lora_keys(model))

        self.assertEqual(model.lora_keys()["lora_unet_a"], "diffusion_model.a.weight")


#--------------------------------------------------------------------------------------------------
# FlowSampler
#--------------------------------------------------------------------------------------------------

def sampling(shift=3.0, multiplier=1.0):
    """ComfyUI's original of the sampling that a FlowSampler has."""
    original = helper.original("comfy.model_sampling")

    class Sampling(original.ModelSamplingDiscreteFlow, original.CONST):
        pass

    sampling = Sampling()

    sampling.set_parameters(shift=shift, multiplier=multiplier)

    return sampling


class Model:
    """What ComfyUI's samplers take for a model: a velocity that depends on all it is given."""

    def __init__(self, sampling):
        self.inner_model = self.model_patcher = self

        self.sampling = sampling

    def get_model_object(self, name):
        return self.sampling

    def velocity(self, x, sigma):
        return (x * 1.7).sin() + sigma

    def __call__(self, x, sigma, **kwargs):
        sigma = sigma.view(-1, *[1] * (x.ndim - 1))

        return self.sampling.calculate_denoised(sigma, self.velocity(x, sigma), x)


SCHEDULERS = "simple", "normal", "beta"


class FlowSamplerInit(helper.Test):
    def test_table(self):
        for shift in 1.0, 3.0:
            for multiplier in 1.0, 1000:
                sampler = adapter.FlowSampler("euler", "simple", shift, multiplier)

                self.same(sampler._table, sampling(shift, multiplier).sigmas)

        self.assertIsNone(sampler.seed)

    def test_unknown(self):
        for names in ("heun", "simple"), ("euler", "karras"):
            with self.assertRaisesRegex(ValueError, "no %s / %s" % names):
                adapter.FlowSampler(*names, 1.0)


class FlowSamplerShifted(helper.Test):
    def test(self):
        t = torch.linspace(0, 1, 9)

        for shift in 1.0, 3.0, 12.0:
            expected = helper.original("comfy.model_sampling").time_snr_shift(shift, t)

            self.same(adapter.FlowSampler("euler", "simple", shift)._shifted(t), expected)


class FlowSamplerSigma(helper.Test):
    def test(self):
        t = torch.linspace(0, 1000, 9)

        self.same(adapter.FlowSampler("euler", "simple", 3.0, 1000)._sigma(t),
                  sampling(3.0, 1000).sigma(t))

    def test_model(self):
        sampler = adapter.FlowSampler("euler", "simple", 3.0, sigma=lambda t: t * 0.5)

        self.assertEqual(sampler._sigma(0.5), 0.25)


class FlowSamplerPercentToSigma(helper.Test):
    def test(self):
        sampler = adapter.FlowSampler("euler", "simple", 3.0, 1000)

        for percent in -1.0, 0.0, 1e-4, 0.5, 1.0, 2.0:
            self.assertEqual(sampler.percent_to_sigma(percent),
                             sampling(3.0, 1000).percent_to_sigma(percent))

    def test_model(self):
        sampler = adapter.FlowSampler("euler", "simple", 3.0, 10, sigma=lambda t: t / 20)

        self.assertEqual([sampler.percent_to_sigma(percent) for percent in (0.0, 0.5, 1.0)],
                         [1.0, 0.25, 0.0])


class FlowSamplerSchedule(helper.Test):
    def test(self):
        samplers = helper.original("comfy.samplers")

        # NOTE: At the smallest shift the last sigma is already 0. Above 100 steps beta has the
        #       same one twice.
        for shift in 0.001, 1.0, 3.0, 12.0:
            for name in SCHEDULERS:
                for steps in 1, 2, 4, 30, 400:
                    with self.subTest(shift=shift, scheduler=name, steps=steps):
                        sampler = adapter.FlowSampler("euler", name, shift, 1000)

                        original = getattr(samplers, name + "_scheduler")

                        self.same(sampler._schedule(steps), original(sampling(shift, 1000), steps))

    def bench(self):
        samplers = [adapter.FlowSampler("euler", name, 3.0) for name in SCHEDULERS]

        return lambda: [sampler._schedule(30) for sampler in samplers]


class FlowSamplerSetTimesteps(helper.Test):
    def test_denoise(self):
        node = helper.original("comfy_extras.nodes_custom_sampler").BasicScheduler

        for denoise in 1.0, 0.6, 0.25:
            sampler = adapter.FlowSampler("euler", "simple", 3.0, 1000)

            sampler.set_timesteps(4, denoise=denoise)

            self.same(sampler.sigmas,
                      node.execute(Model(sampling(3.0, 1000)), "simple", 4, denoise)[0])

            self.same(sampler.timesteps, sampler.sigmas[:-1] * 1000)

    def test_first_sigma(self):
        # NOTE: er_sde can't start at 1, a run from a latent doesn't.
        original = helper.original("comfy.k_diffusion.sampling").offset_first_sigma_for_snr

        for denoise in 1.0, 0.5:
            sampler = adapter.FlowSampler("er_sde", "simple", 3.0)

            sampler.set_timesteps(4, denoise=denoise)

            sigmas = adapter.FlowSampler("euler", "simple", 3.0)

            sigmas.set_timesteps(4, denoise=denoise)

            self.same(sampler.sigmas, original(sigmas.sigmas, sampling()))


class FlowSamplerNoise(helper.Test):
    def test(self):
        x = helper.noise(1, 4, 8)

        original = helper.original("comfy.k_diffusion.sampling").default_noise_sampler(x, seed=7)

        sampler = adapter.FlowSampler("er_sde", "simple", 3.0)

        sampler.seed = 7
        sampler.set_timesteps(4)

        for _ in range(2):
            self.same(sampler._noise(x), original(None, None))

    def test_no_seed(self):
        sampler = adapter.FlowSampler("er_sde", "simple", 3.0)

        sampler.set_timesteps(4)

        torch.manual_seed(1)
        value = sampler._noise(torch.zeros(8))

        torch.manual_seed(1)
        self.same(value, torch.randn(8))


class FlowSamplerStep(helper.Test):
    """A whole run of a sampler, against ComfyUI's."""

    sampler = "euler"

    options = {}

    def run_steps(self, sampler, x):
        sampler.seed = 7

        for timestep in sampler.timesteps:
            x, = sampler.step(Model(None).velocity(x, timestep), timestep, x)

        return x

    def test(self):
        original = getattr(helper.original("comfy.k_diffusion.sampling"),
                           self.sampler if self.options else "sample_" + self.sampler)

        x = helper.noise(1, 4, 8, 8)

        for scheduler in SCHEDULERS:
            for steps in 1, 2, 3, 8:
                for denoise in 1.0, 0.5:
                    with self.subTest(scheduler=scheduler, steps=steps, denoise=denoise):
                        sampler = adapter.FlowSampler(self.sampler, scheduler, 3.0)

                        sampler.set_timesteps(steps, denoise=denoise)

                        expected = original(Model(sampling()), x, sampler.sigmas,
                                            extra_args={"seed": 7}, disable=True, **self.options)

                        self.same(self.run_steps(sampler, x), expected)

    def bench(self):
        sampler = adapter.FlowSampler(self.sampler, "simple", 3.0)

        x, velocity = helper.noise(1, 16, 128, 128), helper.noise(1, 16, 128, 128, seed=1)

        def call():
            sampler.set_timesteps(4)

            latent = x

            for timestep in sampler.timesteps:
                latent, = sampler.step(velocity, timestep, latent)

        return call


class FlowSamplerResMultistep(FlowSamplerStep):
    sampler = "res_multistep"

    # NOTE: ComfyUI's sample_res_multistep.
    options = {"eta": 0}


class FlowSamplerErSde(FlowSamplerStep):
    sampler = "er_sde"


#--------------------------------------------------------------------------------------------------
# Attention, rope, prefetch, LoRA
#--------------------------------------------------------------------------------------------------

class UseComfyAttention(helper.Test):
    """ComfyUI's attention in place of torch's. Without a GPU there is none, so what it asks of
    torch is recorded."""

    def install(self, nvidia=True, l2_size=0, overrides={}):
        """Returns the calls that torch gets, [backends, q, k, v, args, kwargs]."""
        import torch.nn.attention

        self.calls = calls = []

        self.backends = None

        @contextlib.contextmanager
        def sdpa_kernel(backends, set_priority):
            self.assertTrue(set_priority)

            self.backends = backends

            yield

            self.backends = None

        def attention(q, k, v, *args, **kwargs):
            calls.append((self.backends, q, k, v, args, kwargs))

            return q

        self.patch(F, "scaled_dot_product_attention", attention)
        self.patch(torch.nn.attention, "sdpa_kernel", sdpa_kernel)
        self.patch(mm, "is_nvidia", lambda: nvidia)
        self.patch(ops, "SDPA_BACKEND_PRIORITY", ["flash"])
        self.patch(ops, "SDPA_PRIORITY_OVERRIDES", overrides)
        self.patch(ops, "SDPA_CONTIGUOUS_KV_L2_SIZE", l2_size)
        self.patch(adapter, "_sdpa_patched", False)

        self.assertIs(adapter.use_comfy_attention(), True)

        # NOTE: Once for the process.
        installed = F.scaled_dot_product_attention

        self.assertIs(adapter.use_comfy_attention("model"), True)
        self.assertIs(F.scaled_dot_product_attention, installed)

        return calls

    def values(self, heads=8, size=128, dtype=torch.float32):
        """A query of 8 heads, a key and a value of `heads`."""
        return [torch.zeros(1, count, size, 128, dtype=dtype) for count in (8, heads, heads)]

    def test_no_gpu(self):
        torch_attention = F.scaled_dot_product_attention

        self.patch(adapter, "_sdpa_patched", False)
        self.patch(ops, "SDPA_BACKEND_PRIORITY", None)

        self.assertIs(adapter.use_comfy_attention(), False)
        self.assertIs(F.scaled_dot_product_attention, torch_attention)

    def test_priority(self):
        calls = self.install()

        q, k, v = self.values()

        # NOTE: diffusers names them, ComfyUI doesn't.
        F.scaled_dot_product_attention(q, k, v, None, 0.0, is_causal=False)
        F.scaled_dot_product_attention(query=q, key=k, value=v, attn_mask=None)
        F.scaled_dot_product_attention(q, k, value=v)

        for backends, *values, args, kwargs in calls:
            self.assertEqual(backends, ["flash"])
            self.assertTrue(all(a is b for a, b in zip(values, (q, k, v))))

        self.assertEqual([call[4:] for call in calls],
                         [((None, 0.0), {"is_causal": False}), ((), {"attn_mask": None}),
                          ((), {})])

        # NOTE: A small one is left to torch.
        F.scaled_dot_product_attention(*self.values(size=8))

        self.assertIsNone(calls[3][0])

        self.install(overrides={CPU: ["cudnn"]})

        F.scaled_dot_product_attention(q, k, v)

        self.assertEqual(self.calls[0][0], ["cudnn"])

    def test_dtypes(self):
        """Inputs of several dtypes run in the smallest one, a fp16 model's."""
        calls = self.install()

        q, k, v = self.values(size=8)

        F.scaled_dot_product_attention(q, k, v.half())
        F.scaled_dot_product_attention(q.int(), k.long(), v.int())

        self.assertEqual([[value.dtype for value in call[1:4]] for call in calls],
                         [[torch.float16] * 3, [torch.int32, torch.int64, torch.int32]])

    def test_contiguous(self):
        """A key whose heads are too large for the cache is copied first, on some AMD."""
        for size, expected in (1 << 30, False), (1000, True):
            calls = self.install(l2_size=size)

            q, k, v = self.values()

            k, v = (value.transpose(1, 2).contiguous().transpose(1, 2) for value in (k, v))

            F.scaled_dot_product_attention(q, k, v)

            self.assertEqual([value.is_contiguous() for value in calls[0][2:4]], [expected] * 2)

    def test_groups(self):
        """A key with fewer heads is repeated where the GPU can't do it, with a mask only."""
        mask = torch.zeros(1, 1, 128, 128)

        for name in "flash", "cudnn", "efficient":
            self.patch(torch.backends.cuda, "can_use_%s_attention" % name, lambda params: native)

        self.patch(torch.backends.cuda, "SDPAParams", lambda *args: args)

        for nvidia, native, args, heads in (False, True, (mask,), 8), (True, True, (mask,), 2), \
                (True, False, (mask,), 8), (True, False, (mask, 0.0, False), 8), \
                (False, True, (), 2), (True, False, (), 2):
            with self.subTest(nvidia=nvidia, native=native, args=len(args)):
                calls = self.install(nvidia)

                F.scaled_dot_product_attention(*self.values(2), *args, enable_gqa=True)

                self.assertEqual([value.shape[1] for value in calls[0][2:4]], [heads] * 2)
                self.assertEqual(calls[0][5], {"enable_gqa": heads == 2})


def rope(length=32, size=16):
    """The frequencies that diffusers makes for the positions, (cos, sin)."""
    from diffusers.models.embeddings import get_1d_rotary_pos_embed

    return get_1d_rotary_pos_embed(size, torch.arange(length), use_real=True,
                                   repeat_interleave_real=True)


class BuildFreqsCis(helper.Test):
    def test(self):
        """The same as what ComfyUI computes from the positions."""
        from comfy.ldm.flux.math import rope as comfy_rope

        expected = comfy_rope(torch.arange(32)[None], 16, 10000)

        value = adapter._build_freqs_cis(*rope())

        self.assertEqual((value.shape, value.dtype), (expected[0].shape, torch.float32))

        self.assertLess((value - expected[0]).abs().max(), 1e-5)


class MakeKitchenRope(helper.Test):
    def apply(self, **options):
        """Returns a rope and the calls that go to diffusers instead."""
        from diffusers.models.embeddings import apply_rotary_emb

        self.others = []

        def original(*args):
            self.others.append(args)

            return apply_rotary_emb(*args)

        return adapter._make_kitchen_rope(original), original

    def test(self):
        for axis, shape in (2, (1, 4, 32, 16)), (1, (1, 32, 4, 16)):
            apply, original = self.apply()

            x, freqs = helper.noise(*shape).to(torch.bfloat16), rope()

            with torch.no_grad():
                for _ in range(2):
                    value = apply(x, freqs, sequence_dim=axis)

                self.assertEqual(self.others, [])

                expected = original(x, freqs, True, -1, axis)

                self.assertEqual(value.dtype, torch.bfloat16)
                self.assertLess((value - expected).abs().max(), 0.05)

    def test_cache(self):
        """The frequencies are packed once for all the blocks of a step."""
        builds = []

        build = adapter._build_freqs_cis

        self.patch(adapter, "_build_freqs_cis", lambda *args: builds.append(1) or build(*args))

        apply, _ = self.apply()

        x, freqs = helper.noise(1, 32, 32, 16).half(), rope()

        with torch.no_grad():
            for other, axis, expected in (freqs, 2, 1), (freqs, 2, 1), (freqs, 1, 2), \
                    (rope(), 1, 3), ((freqs[0], rope()[1]), 1, 4):
                apply(x, other, sequence_dim=axis)

                self.assertEqual(len(builds), expected)

    def test_others(self):
        """What isn't the rope of Flux, at inference, in half precision, stays diffusers'."""
        apply, original = self.apply()

        x, freqs = helper.noise(1, 4, 32, 16).half(), rope()

        apply(x, freqs)

        with torch.no_grad():
            apply(x.float(), freqs)
            apply(x, freqs, use_real_unbind_dim=-2)
            apply(x.transpose(1, 2), torch.polar(*rope(32, 8))[None], use_real=False)

            with self.assertRaises(ValueError):
                apply(x, freqs, sequence_dim=3)

        self.assertEqual(len(self.others), 5)

    def test_no_kitchen(self):
        from comfy import quant_ops

        x, freqs = helper.noise(1, 4, 32, 16).half(), rope()

        with torch.no_grad():
            self.patch(quant_ops, "_CK_AVAILABLE", False)

            apply, original = self.apply()

            self.same(apply(x, freqs), original(x, freqs))

            self.patch(quant_ops, "_CK_AVAILABLE", True)
            self.patch(quant_ops, "ck", None)

            apply, _ = self.apply()

            apply(x, freqs)

        self.assertEqual(len(self.others), 1)

    def bench(self):
        apply, _ = self.apply()

        x, freqs = helper.noise(1, 8, 1024, 64).to(torch.bfloat16), rope(1024, 64)

        def call():
            with torch.no_grad():
                for _ in range(4):
                    apply(x, freqs)

        return call


class UseKitchenRope(helper.Test):
    def test(self):
        module = types.ModuleType("transformer")

        self.enterContext(mock.patch.dict(sys.modules, transformer=module))

        model = type("Model", (), {"__module__": "transformer"})()

        # NOTE: A model without this rope is left as it is, Z-Image's.
        self.assertIs(adapter.use_kitchen_rope(model), False)
        self.assertFalse(hasattr(module, "apply_rotary_emb"))

        module.apply_rotary_emb = original = lambda *args: args

        self.patch(adapter, "_KITCHEN_ROPE", False)

        self.assertIs(adapter.use_kitchen_rope(model), False)
        self.assertIs(module.apply_rotary_emb, original)

        self.patch(adapter, "_KITCHEN_ROPE", True)

        self.assertIs(adapter.use_kitchen_rope(model), True)

        installed = module.apply_rotary_emb

        self.assertEqual(installed(torch.zeros(1), "other"), (mock.ANY, "other", True, -1, 2))

        self.assertIs(adapter.use_kitchen_rope(model), False)
        self.assertIs(module.apply_rotary_emb, installed)


class InstallPrefetch(helper.Test):
    def install(self, net, queue=True):
        """What ComfyUI is asked during a forward."""
        from comfy import model_prefetch

        self.asked = []

        def make(blocks, device, options):
            self.assertEqual((device, options), (CPU, {"prefetch_dynamic_vbars": True}))

            return blocks if queue else None

        self.patch(model_prefetch, "make_prefetch_queue", make)
        self.patch(model_prefetch, "prefetch_queue_pop",
                   lambda queue, device, block: self.asked.append((len(queue), device, block)))

        return adapter.install_prefetch(net)

    def test(self):
        net = Net(blocks=3)

        expected = net(*INPUTS)

        # NOTE: The layers of this list run one per step, not in turn.
        net.heads  = torch.nn.ModuleList(torch.nn.Linear(1, 1) for _ in range(2))
        net.single = torch.nn.ModuleList([Block(1)])

        self.assertEqual(self.install(net), 1)

        for call in lambda: net(*INPUTS), lambda: net(INPUTS[0], words=INPUTS[1]):
            self.asked.clear()

            self.same(call(), expected)

            self.assertEqual(self.asked, [(3, CPU, block) for block in (*net.blocks, None)])

    def test_off(self):
        """Without comfy-aimdo ComfyUI gives no queue."""
        net = Net()

        self.install(net, queue=False)

        net(*INPUTS)

        self.assertEqual(self.asked, [])

        self.assertEqual(self.install(torch.nn.Linear(1, 1)), 0)

    def test_no_tensor(self):
        """A call without a tensor says nothing of the device."""
        net = Net()

        net.forward = lambda *args: net.blocks[0]("block")

        for block in net.blocks:
            block.forward = lambda x: x

        self.install(net)

        self.assertEqual((net(), self.asked), ("block", []))

        # NOTE: The model knows its device here, not its block.
        net(INPUTS[0])

        self.assertEqual(self.asked, [(2, CPU, None)])

    def bench(self):
        net = Net(blocks=30)

        adapter.install_prefetch(net)

        return lambda: net(*INPUTS)


class AddLora(helper.Test):
    names = ("blocks.0.linear", "transformer.blocks.0.linear", "diffusion_model.blocks.0.linear",
             "lora_unet_blocks_0_linear", "other.name")

    def net(self):
        net = Net()

        adapter.comfy_ize(net)

        return net, adapter.build_patcher(net)

    def save(self, *names, suffixes=("lora_down", "lora_up")):
        """Saves a LoRA of rank 2 for these layers. Returns its path."""
        path = os.path.join(self.folder(), "a.safetensors")

        sd = {}

        for name in names:
            for suffix, shape in zip(suffixes, ((2, 16), (16, 2))):
                sd["%s.%s.weight" % (name, suffix)] = helper.noise(*shape, seed=len(suffix))

            sd[name + ".alpha"] = torch.tensor(1.0)

        save_file(sd, path)

        return path

    def test(self):
        """Each way a file can name its layers, applied to the weight while it is streamed."""
        down, up = helper.noise(2, 16, seed=9), helper.noise(16, 2, seed=7)

        for name in self.names:
            net, patcher = self.net()

            weight = net.blocks[0].linear.weight.clone()

            count = adapter.add_lora(patcher, [(self.save(name), 0.5)],
                                     {"other.name": "blocks.0.linear.weight"})

            self.assertEqual(count, 1)

            patcher.load(CPU, lowvram_model_memory=1)

            x = INPUTS[0]

            # NOTE: alpha is half of the rank.
            expected = F.linear(x, weight + 0.5 * 0.5 * up @ down, net.blocks[0].linear.bias)

            self.assertLess((net.blocks[0].linear(x) - expected).abs().max(), 1e-5)

            self.same(net.blocks[0].linear.weight.data, weight)

    def test_several(self):
        net, patcher = self.net()

        files = [(self.save("input", suffixes=("lora_A", "lora_B")), 1.0),
                 (self.save("input", "norm", "unknown"), 0.5)]

        self.assertEqual(adapter.add_lora(patcher, files), 3)

        self.assertEqual({name: len(patches) for name, patches in patcher.patches.items()},
                         {"input.weight": 2, "norm.weight": 1})

        self.assertEqual(adapter.add_lora(patcher, []), 0)

    def bench(self):
        net = Net(blocks=40)

        patcher = adapter.build_patcher(net)

        path = self.save(*("blocks.%d.linear" % index for index in range(40)))

        def call():
            patcher.patches.clear()

            adapter.add_lora(patcher, [(path, 1.0)])

        return call


class BuildDynamicPatcher(helper.Test):
    def test(self):
        from comfy import storage

        files = []

        self.patch(storage, "model_fast_disk", lambda paths: files.append(paths) or True)

        net = Net()

        # NOTE: On a CPU ComfyUI makes a plain one.
        patcher = adapter.build_dynamic_patcher(net)

        self.assertEqual((type(patcher), patcher.load_device, patcher.offload_device),
                         (model_patcher.ModelPatcher, CPU, CPU))

        net._offloader_files = ["a"]

        created = []

        self.patch(model_patcher, "ModelPatcherDynamic",
                   lambda *args, **options: created.append((args, options)))

        adapter.build_dynamic_patcher(net, "cuda", "cpu", 10)

        self.assertEqual(created, [((net,), {"load_device": "cuda", "offload_device": "cpu",
                                             "size": 10, "fast_disk": True})])

        self.assertEqual(files, [[], ["a"]])


#--------------------------------------------------------------------------------------------------
# VAE
#--------------------------------------------------------------------------------------------------

def shapes(**names):
    return {name.replace("__", "."): torch.empty(shape, device="meta")
            for name, shape in names.items()}


FLUX = shapes(bn__running_mean=(1,), decoder__conv_in__weight=(128, 32, 1, 1),
              post_quant_conv__weight=(32, 32))

H3 = "decoder.transformer_blocks.0.scale1"

# {name: (what tells the file from the others, a latent, the pixels it stands for)}, one per kind
# of VAE that an engine has.
VAES = {
    "wan": ({"decoder.middle.0.residual.0.gamma": None,
             **shapes(encoder__conv1__weight=(8, 3), decoder__head__0__gamma=(8,),
                      decoder__head__2__weight=(3, 8, 3, 3, 3))},
            (1, 16, 2, 8, 6), (1, 3, 5, 64, 48)),

    "qwen": ({"decoder.middle.0.residual.0.gamma": None,
              "decoder.upsamples.0.upsamples.0.residual.2.weight": None,
              **shapes(encoder__conv1__weight=(8, 4), decoder__head__0__gamma=(8,),
                       decoder__head__2__weight=(4, 8, 1, 3, 3))},
             (1, 64, 6, 4), (1, 4, 96, 64)),

    "flux": (FLUX, (1, 128, 6, 4), (1, 3, 96, 64)),

    "h3_image": ({H3: None, **shapes(decoder__proj_out__weight=(768,),
                                     decoder__x_embedder__weight=(1024,))},
                 (1, 24, 1, 6, 4), (1, 3, 1, 96, 64)),

    "h3_video": ({H3: None, "encoder.conv_in.weight": None,
                  **{"encoder.down.%d.block.%d.conv1.weight" % (level, block): None
                     for level in range(6) for block in range(2)}},
                 (1, 24, 2, 6, 4), (1, 3, 5, 96, 64)),

    "h3_audio": ({"pre_block.attn.zero_k_bias": None}, (1, 32, 2, 4), (1, 2, 3200)),

    "seedvr2": ({"decoder.up_blocks.2.upsamplers.0.upscale_conv.weight": None},
                (1, 16, 2, 8, 6), (1, 3, 5, 64, 48))
}


class Vae:
    """ComfyUI's VAEs, tiny ones of random weights, ours against its own."""

    def setUp(self):
        from comfy.ldm.minimax import audio_vae, vae
        from comfy.ldm.modules.diffusionmodules import model
        from comfy.ldm.seedvr import vae as seedvr

        # NOTE: As a pipeline runs them.
        self.enterContext(torch.inference_mode())

        for module, name, sizes in (model, "Encoder", {"ch": 32}), \
                (vae, "EncoderFCN3D", {"ch": 32}), \
                (audio_vae, "MiniMaxH3AudioVAE", {"encoder_dim": 4, "latent_dim": 64,
                                                  "decoder_dim": 128}):
            self.patch(module, name, smaller(getattr(module, name), sizes))

        self.patch(seedvr, "BYTEDANCE_BLOCK_OUT_CHANNELS", (32, 32, 32, 32))

    def weights(self, name):
        """The weights of the file of a VAE."""
        model, _ = adapter._comfy_vae_model(dict(VAES[name][0]))

        sd = helper.weights(model)

        if name == "flux":
            sd["bn.running_var"].abs_()

        return sd

    def vae(self, name, sd=None, metadata=None):
        path = os.path.join(self.folder(), "a.safetensors")

        save_file(sd or self.weights(name), path, metadata)

        return adapter.ComfyVAE(path, {"z_dim": 16})

    def both(self, name):
        """Ours and ComfyUI's, built from the same weights."""
        sd = self.weights(name)

        return self.vae(name, sd), helper.original("comfy.sd").VAE(dict(sd))

    def full(self, *models, name="decode"):
        """Models that run out of memory the first time they are called."""
        for model in models:
            call = getattr(model, name)

            def fail(*args, model=model, call=call, **kwargs):
                setattr(model, name, call)

                raise mm.OOM_EXCEPTION("full")

            setattr(model, name, fail)


def smaller(model, sizes):
    return lambda *args, **options: model(*args, **{**options, **sizes})


class VaeMemoryUsed(helper.Test):
    def test(self):
        """As ComfyUI estimates a Wan VAE, for a video, and a KL one, for an image."""
        for kind, shape, expected in ("decoding", (1, 16, 4, 8, 6), 2200 * 8 * 6 * 64), \
                ("decoding", (1, 16, 5, 8, 6), 7000 * 8 * 6 * 64), \
                ("encoding", (1, 3, 4, 64, 48), 1500 * 64 * 48), \
                ("encoding", (1, 3, 5, 64, 48), 6000 * 64 * 48), \
                ("decoding", (1, 4, 8, 6), 2178 * 8 * 6 * 64), \
                ("encoding", (1, 3, 64, 48), 1767 * 64 * 48):
            self.assertEqual(adapter._vae_memory_used(kind, shape, torch.bfloat16), expected * 2)


class ComfyVaeModel(Vae, helper.Test):
    def test(self):
        """The model and the settings that ComfyUI gives to the same file."""
        for name, (_, latent, pixels) in VAES.items():
            with self.subTest(name):
                vae, original = self.both(name)

                self.assertIs(type(vae.model), type(original.first_stage_model))

                self.same(vae.model.state_dict(), original.first_stage_model.state_dict())

                for setting in "latent_dim", "latent_channels", "output_channels", \
                        "working_dtypes":
                    self.assertEqual(getattr(vae, setting), getattr(original, setting), setting)

                for setting in "upscale_index_formula", "downscale_index_formula":
                    self.assertEqual(vars(vae).get(setting), getattr(original, setting), setting)

                for setting in "handles_tiling", "disable_offload":
                    self.assertEqual(vars(vae).get(setting, False), getattr(original, setting))

                for setting in "upscale_ratio", "downscale_ratio":
                    value, expected = getattr(vae, setting), getattr(original, setting)

                    if isinstance(expected, tuple):
                        self.assertEqual(value[1:], expected[1:])

                        self.assertEqual([value[0](count) for count in range(1, 100)],
                                         [expected[0](count) for count in range(1, 100)])
                    else:
                        self.assertEqual(value, expected)

                for dtype in torch.float16, torch.float32:
                    for count in 1, 2, 4, 5, 20, 60:
                        for setting, shape in ("memory_used_decode", latent), \
                                ("memory_used_encode", pixels):
                            shape = (*shape[:2], count, *shape[3:]) if len(shape) == 5 \
                                else (*shape[:-1], shape[-1] * count)

                            self.assertEqual(getattr(vae, setting)(shape, dtype),
                                             getattr(original, setting)(shape, dtype))

    def test_flux(self):
        """A file with diffusers' names, or ComfyUI's full decoder, or on an AMD."""
        sd = self.weights("flux")

        names = {"post_quant_conv.": "decoder.post_quant_conv.",
                 "quant_conv.": "encoder.quant_conv."}

        renamed = comfy.utils.state_dict_prefix_replace(dict(sd), names)

        self.same(self.vae("flux", renamed).model.state_dict(), sd)

        full = {**FLUX, **shapes(decoder__conv_in__weight=(512, 32, 1, 1))}

        with torch.device("meta"):
            model, _ = adapter._comfy_vae_model(dict(full))

            self.assertEqual(model.decoder.conv_in.weight.shape[0], 512)

            full.pop("post_quant_conv.weight")

            model, _ = adapter._comfy_vae_model(full)

            self.assertEqual(type(model).__name__, "AutoencodingEngine")

        from comfy.ldm.modules.diffusionmodules import model

        decode, shape = [], VAES["flux"][1]

        for amd, fused in (False, True), (False, False), (True, True):
            self.patch(mm, "is_amd", lambda: amd)
            self.patch(mm, "pytorch_attention_enabled_vae", lambda: False)
            self.patch(model, "fused_norm_served", lambda *args: fused)

            _, settings = adapter._comfy_vae_model(dict(FLUX))

            decode.append(settings["memory_used_decode"](shape, torch.float16))

        self.assertEqual([value / decode[0] for value in decode], [1, 4, 2.73])

    def test_h3_video(self):
        """A file in int8, or one that says which frame is a still."""
        sd = self.weights("h3_video")

        original = helper.original("comfy.sd").VAE

        metadata = {"h3_t1_direct": "true", "h3_t1_output_slice": "2"}

        vae, expected = self.vae("h3_video", sd, metadata), original(dict(sd), metadata=metadata)

        for frames in 1, 2, 7:
            self.assertEqual(vae.memory_used_decode((1, 24, frames, 6, 4), torch.float16),
                             expected.memory_used_decode((1, 24, frames, 6, 4), torch.float16))

        self.assertEqual(vae.model.still_frame, 2)

        sd["decoder.transformer_blocks.0.ff.w1.comfy_quant"] = torch.tensor(
            list(b'{"format": "float8_e4m3fn"}'), dtype=torch.uint8)

        model, _ = adapter._comfy_vae_model(sd)

        self.assertIn("mixed_precision_ops",
                      type(model.decoder.transformer_blocks[0].ff.w1).__qualname__)

    def test_unknown(self):
        for sd in {}, {"decoder.middle.0.residual.0.gamma": None,
                       "decoder.upsamples.0.upsamples.0.residual.2.weight": None}:
            with self.assertRaisesRegex(ValueError, "no comfy/sd.py VAE branch"):
                adapter._comfy_vae_model(sd)


class ComfyVAEInit(helper.Test):
    def test(self):
        # NOTE: Nothing is read until the VAE is used.
        vae = adapter.ComfyVAE("missing", {"z_dim": 16})

        self.assertEqual((vae._path, vae.config.z_dim), ("missing", 16))


class ComfyVAEProcessOutput(helper.Test):
    def test(self):
        self.same(adapter.ComfyVAE.process_output(torch.tensor([-2.0, 0.5, 2.0])),
                  torch.tensor([-1.0, 0.5, 1.0]))


class ComfyVAEGetattr(Vae, helper.Test):
    def test(self):
        vae = self.vae("wan")

        with self.assertRaises(AttributeError):
            vae._other

        self.assertNotIn("model", vars(vae))

        self.assertEqual(vae.latent_channels, 16)
        self.assertEqual(vae.temperal_downsample, [False, True, True])

        with self.assertRaises(AttributeError):
            vae.other


class ComfyVAEBuild(Vae, helper.Test):
    def test(self):
        vae = self.vae("wan")

        vae._build()

        model = vae.model

        vae._build()

        self.assertIs(vae.model, model)

        self.assertEqual((vae.device, vae.vae_dtype, vae.output_device), (CPU, torch.float32, CPU))
        self.assertIs(model.current_patcher, vae.patcher)
        self.assertFalse(model.training)

    def test_missing(self):
        sd = self.weights("wan")

        sd.pop("conv1.bias")

        output = io.StringIO()

        with contextlib.redirect_stdout(output):
            self.vae("wan", sd)._build()

        self.assertEqual(output.getvalue(), "Missing VAE keys ['conv1.bias']\n")

    def test_dynamic(self):
        """A dynamic patcher streams the weights from their file."""
        class Dynamic(model_patcher.ModelPatcher):
            def is_dynamic(self):
                return True

        self.patch(model_patcher, "CoreModelPatcher", Dynamic)
        self.patch(mm, "vae_dtype", lambda *args: torch.bfloat16)

        reads, vae = Reads(self), self.vae("wan")

        vae._build()

        reads.check(vae.model)

        self.assertEqual({tensor.dtype for tensor in reads.tensors}, {torch.float32})

    def test_diffusers(self):
        """A file with diffusers' names is converted first."""
        from comfy import diffusers_convert

        sd = self.weights("wan")

        self.patch(diffusers_convert, "convert_vae_state_dict",
                   lambda renamed: {name: renamed["b." + name] for name in sd})

        renamed = {"b." + name: tensor for name, tensor in sd.items()}

        renamed["decoder.up_blocks.0.resnets.0.norm1.weight"] = torch.zeros(1)

        self.same(self.vae("wan", renamed).model.state_dict(), sd)

    def bench(self):
        vae = self.vae("wan")

        path = vae._path

        return lambda: adapter.ComfyVAE(path, {})._build()


class ComfyVAEDtype(Vae, helper.Test):
    def test(self):
        self.assertEqual(self.vae("wan").dtype, torch.float32)


class ComfyVAETo(helper.Test):
    def test(self):
        vae = adapter.ComfyVAE("missing", {})

        self.assertIs(vae.to("cuda", torch.float16), vae)


class ComfyVAEDecode(Vae, helper.Test):
    def check(self, vae, original, latent, close=0):
        """The same picture as ComfyUI, which has it from 0 to 1 and its channels last."""
        value = vae.decode(latent).sample

        expected = original.decode(latent.clone()).movedim(-1, 1)

        if vae.process_output is adapter.ComfyVAE.process_output:
            value, close = (value + 1) / 2, max(close, 1e-6)

        self.assertEqual(value.shape, expected.shape)
        self.assertLessEqual((value - expected).abs().max(), close)

        return value

    def test(self):
        for name, (_, latent, _) in VAES.items():
            with self.subTest(name):
                self.check(*self.both(name), helper.noise(*latent))

    def test_frame(self):
        """A pipeline gives one frame to a VAE that has none, and wants it back."""
        vae = self.vae("qwen")

        latent = helper.noise(1, 64, 6, 4)

        value, = vae.decode(latent[:, :, None], return_dict=False)

        self.same(value, vae.decode(latent).sample[:, :, None])

    def test_full(self):
        """Out of memory, it goes in tiles, as ComfyUI cuts them."""
        for name, latent in ("wan", (1, 16, 2, 36, 8)), ("flux", (1, 128, 36, 4)), \
                ("h3_video", (1, 24, 2, 20, 4)), ("seedvr2", (1, 16, 1, 36, 8)):
            with self.subTest(name):
                vae, original = self.both(name)

                latent = helper.noise(*latent)

                self.full(vae.model, original.first_stage_model)

                with contextlib.redirect_stdout(io.StringIO()) as output:
                    self.check(vae, original, latent, 1e-5)

                self.assertIn("retrying with tiled VAE decoding", output.getvalue())

    def test_error(self):
        vae = self.vae("wan")

        vae.model.decode = None

        with self.assertRaises(TypeError):
            vae.decode(helper.noise(*VAES["wan"][1]))

    def test_estimate(self):
        """A model that knows what it needs goes in tiles without trying first."""
        vae = self.vae("seedvr2")

        latent = helper.noise(*VAES["seedvr2"][1])

        tiles = []

        self.patch(vae.model, "comfy_decode_estimate_is_reliable", True)
        self.patch(vae, "_decode_tiled_owned", lambda z: tiles.append(z) or z)

        for free, count in (1 << 50, 0), (0, 1):
            self.patch(vae.patcher, "get_free_memory", lambda device: free)

            vae.decode(latent)

            self.assertEqual(len(tiles), count)

    def bench(self):
        vae, latent = self.vae("wan"), helper.noise(1, 16, 1, 16, 16)

        return lambda: vae.decode(latent)


class ComfyVAEEncode(Vae, helper.Test):
    def test(self):
        """The same latent as ComfyUI, which takes its picture from 0 to 1, its channels last."""
        for name, (_, _, pixels) in VAES.items():
            with self.subTest(name):
                vae, original = self.both(name)

                pixels = helper.noise(*pixels).sigmoid()

                value = vae.encode(original.process_input(pixels)).latent_dist.mode()

                # NOTE: ComfyUI takes the frames of a video as a batch.
                self.same(value, original.encode((pixels[0].movedim(1, 0) if pixels.ndim == 5
                                                  else pixels).movedim(1, -1)))

    def test_frame(self):
        vae = self.vae("qwen")

        pixels = helper.noise(1, 4, 96, 64).double()

        dist, = vae.encode(pixels[:, :, None], return_dict=False)

        expected = vae.encode(pixels).latent_dist.sample(generator="any")

        # NOTE: In the dtype of the pipeline.
        self.assertEqual(expected.dtype, torch.float64)

        self.same(dist.sample(), expected[:, :, None])

    def test_full(self):
        for name, pixels in ("wan", (1, 3, 1, 288, 64)), ("flux", (1, 3, 288, 64)), \
                ("h3_video", (1, 3, 1, 288, 64)):
            with self.subTest(name):
                vae, original = self.both(name)

                pixels = helper.noise(*pixels).sigmoid()

                self.full(vae.model, original.first_stage_model, name="encode")

                with contextlib.redirect_stdout(io.StringIO()) as output:
                    value = vae.encode(original.process_input(pixels)).latent_dist.mode()

                self.assertIn("retrying with tiled VAE encoding", output.getvalue())

                expected = original.encode((pixels[:, :, 0] if pixels.ndim == 5
                                            else pixels).movedim(1, -1))

                self.assertLessEqual((value - expected).abs().max(), 1e-5)

    def test_error(self):
        vae = self.vae("wan")

        vae.model.encode = None

        with self.assertRaises(TypeError):
            vae.encode(helper.noise(*VAES["wan"][2]))

    def bench(self):
        vae, pixels = self.vae("wan"), helper.noise(1, 3, 1, 128, 128)

        return lambda: vae.encode(pixels)


class ComfyVAEFullLoad(Vae, helper.Test):
    def test(self):
        for name, expected in ("wan", False), ("seedvr2", True):
            vae = self.vae(name)

            vae._build()

            self.assertIs(vae._full_load(), expected)


class ComfyVAEDecodeTiledOwned(Vae, helper.Test):
    def test(self):
        vae = self.vae("seedvr2")

        calls = []

        vae._build()

        self.patch(vae.model, "decode_tiled", lambda z, **options: calls.append(options))

        latent = torch.zeros(1, 16, 1, 90, 20)

        # NOTE: 256 pixels, unless the model has room for more.
        for prefers, tile in (None, 32), (lambda *args: 16, 32), (lambda *args: 64, 64):
            self.patch(vae.model, "preferred_decode_tile", prefers)

            needed = []

            self.patch(mm, "load_models_gpu", lambda models, **options: needed.append(options))

            vae._decode_tiled_owned(latent)

            self.assertEqual(calls.pop(), {"tile_x": tile, "tile_y": tile, "overlap": tile // 4})

            self.assertEqual(needed, [{"force_full_load": True,
                                       "memory_required": vae.memory_used_decode(
                                           (1, 16, 1, tile, 20), torch.float32)}])


class ComfyVAEDecodeTiled(Vae, helper.Test):
    def test(self):
        vae, original = self.both("flux")

        latent = helper.noise(1, 128, 12, 20)

        value = vae.decode_tiled_(latent, 8, 8, 2).clamp(-1, 1)

        self.assertLess(((value + 1) / 2 - original.decode_tiled_(latent, 8, 8, 2)).abs().max(),
                        1e-5)

    def bench(self):
        vae, latent = self.vae("qwen"), helper.noise(1, 64, 6, 6)

        vae._build()

        return lambda: vae.decode_tiled_(latent, 4, 4, 1)


class ComfyVAEDecodeTiled3d(Vae, helper.Test):
    def test(self):
        """The tiles that ComfyUI picks for the memory there is."""
        vae, original = self.both("wan")

        latent = helper.noise(1, 16, 9, 70, 40)

        tiles = []

        self.patch(comfy.utils, "tiled_scale_multidim",
                   lambda z, call, **options: tiles.append(options) or torch.zeros(1, 3, 1, 1, 1))

        for memory in 1 << 30, 20 << 30, 1 << 50:
            self.patch(mm, "get_total_memory", lambda device: memory)

            self.full(original.first_stage_model)

            tiles.clear()

            vae.decode_tiled_3d(latent)
            original.decode(latent)

            for name in "tile", "overlap", "upscale_amount", "out_channels", "index_formulas":
                value, expected = (tuple(map(str, options[name])) if name == "upscale_amount"
                                   else options[name] for options in tiles)

                if name != "upscale_amount":
                    self.assertEqual(value, expected, name)

    def bench(self):
        vae, latent = self.vae("wan"), helper.noise(1, 16, 1, 40, 4)

        vae._build()

        return lambda: vae.decode_tiled_3d(latent)


class ComfyVAEEncodeTiled(Vae, helper.Test):
    def test(self):
        vae, original = self.both("flux")

        pixels = helper.noise(1, 3, 192, 320).sigmoid()

        value = vae.encode_tiled_(original.process_input(pixels), 128, 128, 32)

        self.assertLess((value - original.encode_tiled_(pixels, 128, 128, 32)).abs().max(), 1e-5)

    def bench(self):
        vae, pixels = self.vae("qwen"), helper.noise(1, 4, 96, 96)

        vae._build()

        return lambda: vae.encode_tiled_(pixels, 64, 64, 16)


class ComfyVAEEncodeTiled3d(Vae, helper.Test):
    def test(self):
        vae, original = self.both("wan")

        pixels = helper.noise(1, 3, 5, 320, 64).sigmoid()

        value = vae.encode_tiled_3d(original.process_input(pixels))

        self.same(value, original.encode_tiled_3d(pixels, tile_x=256, tile_y=256))

    def bench(self):
        vae, pixels = self.vae("wan"), helper.noise(1, 3, 1, 320, 64)

        vae._build()

        return lambda: vae.encode_tiled_3d(pixels)


class InstallTiledVaeFallback(helper.Test):
    class Vae:
        """A VAE of diffusers', which runs out of memory unless it goes in tiles."""

        dtype, error = torch.float16, None

        def __init__(self):
            self.calls, self.tiled = [], False

        def enable_tiling(self):
            self.tiled = True

        def disable_tiling(self):
            self.tiled = False

        def decode(self, z, scale=1):
            self.calls.append(self.tiled)

            if self.error and not self.tiled:
                raise self.error

            return scale

        encode = decode

    def install(self, vae):
        bounds = []

        adapter.install_tiled_vae_fallback(SimpleNamespace(vae=vae), bounds.append)

        return bounds

    def test(self):
        vae = self.Vae()

        bounds = self.install(vae)

        self.assertEqual((vae.decode(torch.zeros(1), scale=2), vae.encode(z=torch.zeros(1))),
                         (2, 1))

        self.assertEqual((bounds, vae.calls), (["decoding", "encoding"], [False, False]))

        vae.error = mm.OOM_EXCEPTION("full")

        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(vae.encode(torch.zeros(1), 3), 3)

        self.assertEqual(output.getvalue(), "Warning: Ran out of memory when regular VAE encoding,"
                                            " retrying with tiled VAE encoding.\n")

        self.assertEqual((vae.calls[2:], vae.tiled), ([False, True], False))

        vae.error = ValueError("other")

        with self.assertRaisesRegex(ValueError, "other"):
            vae.decode(torch.zeros(1))

    def test_estimate(self):
        """On a device, it makes room first, and goes in tiles at once when there isn't enough."""
        vae, freed = self.Vae(), []

        vae.memory_used_encode = lambda shape, dtype: 5 << 30

        self.install(vae)

        self.patch(mm, "free_memory", lambda size, device: freed.append((size, device.type)))

        # NOTE: A tensor that is on no CPU is enough for it.
        latent = torch.zeros(1, 4, 64, 64, device="meta")

        decode = adapter._vae_memory_used("decoding", latent.shape, torch.float16)

        for free, tiled in (6 << 30, False), (0, True):
            self.patch(mm, "get_free_memory", lambda device: free)

            vae.decode(latent)
            vae.encode(latent)

            self.assertEqual(vae.calls[-2:], [tiled, tiled])

        self.assertEqual(freed[:2], [(max(mm.minimum_inference_memory(),
                                          size + mm.extra_reserved_memory()), "meta")
                                     for size in (decode, 5 << 30)])

    def test_comfy(self):
        """ComfyUI's VAE has its own fallback: it only ends the sampler's node first."""
        vae = adapter.ComfyVAE("missing", {})

        self.patch(vae, "decode", lambda z: z + 1)
        self.patch(vae, "encode", lambda x: x + 2)

        bounds = self.install(vae)

        self.assertEqual((vae.decode(1), vae.encode(1)), (2, 3))

        self.assertEqual(bounds, ["decoding", "encoding"])

        adapter.install_tiled_vae_fallback(SimpleNamespace(vae=vae))

        self.assertEqual((vae.decode(1), len(bounds)), (2, 3))

    def test_no_boundary(self):
        vae, own = self.Vae(), adapter.ComfyVAE("missing", {})

        self.patch(own, "decode", lambda z: z)

        for vae in vae, own:
            adapter.install_tiled_vae_fallback(SimpleNamespace(vae=vae))

            vae.decode(torch.zeros(1))

    def test_none(self):
        """Nothing to do without a VAE, or for one that has no tiles, or no encoder."""
        adapter.install_tiled_vae_fallback(SimpleNamespace())

        vae = SimpleNamespace(decode=len)

        self.install(vae)

        self.assertEqual(vars(vae), {"decode": len})

        vae.enable_tiling = None

        self.install(vae)

        self.assertNotIn("encode", vars(vae))


#--------------------------------------------------------------------------------------------------
# Prompts
#--------------------------------------------------------------------------------------------------

class InstallUnpaddedEncode(helper.Test):
    def encode(self, *output):
        pipe = SimpleNamespace(encode_prompt=lambda *args, **kwargs: output)

        adapter.install_unpadded_encode(pipe)

        return pipe.encode_prompt("prompt", size=1)

    def test(self):
        """The tokens of the prompt alone, wherever the padding is."""
        embeds = helper.noise(2, 5, 3, 4)

        mask = torch.tensor([[1, 1, 0, 0, 1], [0, 1, 1, 1, 0]])

        for dtype in torch.bool, torch.int64:
            value, kept = self.encode(embeds, mask.to(dtype))

            self.same(value, torch.stack([embeds[0, [0, 1, 4]], embeds[1, 1:4]]))

            self.assertIsNone(kept)

        value, kept = self.encode(embeds, torch.ones(2, 5))

        # NOTE: A mask has no floating point, this is something else.
        self.same((value, kept), (embeds, torch.ones(2, 5)))

        value, kept = self.encode(embeds, torch.ones(2, 5, dtype=torch.bool))

        self.assertIs(value, embeds)
        self.assertIsNone(kept)

    def test_lengths(self):
        embeds = helper.noise(2, 4, 3)

        value, kept = self.encode(embeds, torch.tensor([[1, 0, 0, 1], [0, 1, 1, 1]]).bool())

        self.same(value, torch.stack([torch.cat([embeds[0, [0, 3]], torch.zeros(1, 3)]),
                                      embeds[1, 1:]]))

        self.same(kept, torch.tensor([[True, True, False], [True, True, True]]))

    def test_other(self):
        """What isn't a prompt and its mask is left as it is."""
        embeds = torch.zeros(1, 4, 3)

        for output in (embeds,), (embeds, None), (embeds, embeds), \
                (embeds, torch.zeros(1, 5, dtype=torch.int64)):
            self.same(self.encode(*output), output)

    def test_none(self):
        pipe = SimpleNamespace()

        adapter.install_unpadded_encode(pipe)

        self.assertEqual(vars(pipe), {})

        pipe.encode_prompt = len

        adapter.install_unpadded_encode(pipe)

        installed = pipe.encode_prompt

        adapter.install_unpadded_encode(pipe)

        self.assertIs(pipe.encode_prompt, installed)

    def bench(self):
        embeds, mask = helper.noise(1, 512, 1024), torch.arange(512)[None] % 8 == 0

        pipe = SimpleNamespace(encode_prompt=lambda: (embeds, mask))

        adapter.install_unpadded_encode(pipe)

        return pipe.encode_prompt


class InstallEncodeCache(helper.Test):
    def pipe(self, output=torch.zeros(1), **options):
        """A pipeline, and the prompts that it really encodes."""
        calls = []

        def encode(*args, **kwargs):
            calls.append(args or kwargs)

            return output

        pipe = SimpleNamespace(encode_prompt=encode, device=CPU, **options)

        adapter.install_encode_cache(pipe)

        return pipe, calls

    def test(self):
        embeds = helper.noise(1, 4)

        pipe, calls = self.pipe((embeds, [None, embeds]), _execution_device=None)

        for _ in range(2):
            self.same(pipe.encode_prompt("a"), (embeds, [None, embeds]))

        pipe.encode_prompt("b")
        pipe.encode_prompt("a", size=1)

        self.assertEqual(len(calls), 3)

        # NOTE: It is kept in the RAM, and given back where the pipeline runs.
        pipe._execution_device = torch.device("meta")

        self.assertEqual(pipe.encode_prompt("a")[1][1].device.type, "meta")

        self.assertEqual(len(calls), 3)

    def test_keys(self):
        """Two calls are the same when the content of all they are given is."""
        pipe, calls = self.pipe()

        def image(value, mode="RGB"):
            return Image.new(mode, (4, 4), value)

        for count, call in enumerate((
                lambda: "a", lambda: ["a"], lambda: ["a", None], lambda: 1.5, lambda: CPU,
                lambda: torch.float16, lambda: torch.zeros(4), lambda: torch.ones(4),
                lambda: torch.zeros(2, 2), lambda: torch.zeros(4).bfloat16(),
                lambda: torch.zeros(4).half(), lambda: torch.tensor(1.0),
                lambda: helper.noise(4, 4).T, lambda: np.zeros(3), lambda: image(0),
                lambda: image(1), lambda: image(0, "L"), lambda: [image(0), image(1)],
                lambda: {"image": image(1), "size": 2},
                lambda: {"image": image(1), "size": 3}), 1):
            pipe.encode_prompt(call(), name=call())
            pipe.encode_prompt(call(), name=call())

            self.assertEqual(len(calls), count)

    def test_uncacheable(self):
        """What can't be compared is encoded each time."""
        pipe, calls = self.pipe()

        for value in object(), ["a", object()]:
            calls.clear()

            for _ in range(2):
                pipe.encode_prompt(value)
                pipe.encode_prompt("a", name=value)

            self.assertEqual(len(calls), 4)

    def test_vae(self):
        """The pictures of an edit too, from the same cache."""
        calls, mean = [], helper.noise(4)

        def encode(x):
            calls.append(x)

            return SimpleNamespace(dist=SimpleNamespace(mean=mean, scale=2))

        pipe, prompts = self.pipe(vae=SimpleNamespace(encode=encode))

        for _ in range(2):
            value = pipe.vae.encode(torch.ones(2))

            self.same((value.dist.mean, value.dist.scale), (mean, 2))

        self.assertEqual(len(calls), 1)

        pipe.vae.encode(x=torch.ones(2))

        self.assertEqual(pipe.vae.encode(x=torch.ones(2)).dist.mean.device, CPU)

        # NOTE: The same picture is another entry for the text encoder.
        pipe.encode_prompt(torch.ones(2))

        self.assertEqual((len(calls), len(prompts)), (2, 1))

    def test_memory(self):
        """Short of RAM, the largest and oldest results go first, never the one just made."""
        free = []

        self.patch(mm, "get_free_memory", lambda device: free.pop(0) if free else 1 << 50)

        calls, sizes = [], {"large": 1000, "recent": 1000}

        def encode(name):
            calls.append(name)

            return torch.zeros(sizes.get(name, 1))

        pipe = SimpleNamespace(encode_prompt=encode, device=CPU)

        adapter.install_encode_cache(pipe)

        def encoded(*names):
            calls.clear()

            for name in names:
                pipe.encode_prompt(name)

            return calls

        encoded("small", "large", "recent")

        # NOTE: Asked before looking for one to remove, then before and after each.
        free.extend([0, 0, 1 << 50])

        encoded("new")

        self.assertEqual(encoded("small", "recent", "new", "large"), ["large"])

        free.extend([0] * 5)

        encoded("last")

        self.assertEqual(free, [])

        self.assertEqual(encoded("last", "small", "recent", "new", "large"),
                         ["small", "recent", "new", "large"])

    def test_none(self):
        pipe = SimpleNamespace()

        adapter.install_encode_cache(pipe)

        self.assertEqual(vars(pipe), {})

        pipe, _ = self.pipe(vae=SimpleNamespace())

        installed = pipe.encode_prompt

        adapter.install_encode_cache(pipe)

        self.assertIs(pipe.encode_prompt, installed)

    def bench(self):
        """An edit made again: its picture is read, and nothing is encoded."""
        pipe, _ = self.pipe((helper.noise(1, 512, 1024),))

        image = Image.new("RGB", (1024, 1024))

        return lambda: pipe.encode_prompt("a", image=image)


#--------------------------------------------------------------------------------------------------
# Device
#--------------------------------------------------------------------------------------------------

class SetDevice(helper.Test):
    def test(self):
        self.patch(mm, "cpu_state", mm.cpu_state)
        self.patch(mm, "get_torch_device", lambda: mm.cpu_state)

        for device, state in ("cpu", "CPU"), ("mps", "MPS"), ("cuda", "GPU"), ("cuda:1", "GPU"), \
                (torch.device("cpu"), "CPU"):
            self.assertIs(adapter.set_device(device), mm.CPUState[state])


class Init(helper.Test):
    def test(self):
        """The module as it loads on another computer: a GPU, an older torch, no pinned memory."""
        args = adapter._cli_args

        self.patch(args, "disable_pinned_memory", False)

        for gpu, pinned in (True, "1"), (False, "0"):
            self.patch(args, "cpu", False)
            self.patch(torch.cuda, "is_available", lambda: gpu)
            self.patch(torch.backends.mps, "is_available", lambda: False)

            self.enterContext(mock.patch.dict(os.environ,
                                              {"OFFLOADER_DISABLE_PINNED_MEMORY": pinned}))

            args.disable_pinned_memory = False

            spec = importlib.util.spec_from_file_location("offloader.other", adapter.__file__)

            module = importlib.util.module_from_spec(spec)

            with mock.patch.object(torch.nn, "RMSNorm"):
                del torch.nn.RMSNorm

                spec.loader.exec_module(module)

            self.assertEqual((args.cpu, args.disable_pinned_memory), (not gpu, pinned == "1"))

            self.assertNotIn("RMSNorm", dict(module._OP_MAP).values())
