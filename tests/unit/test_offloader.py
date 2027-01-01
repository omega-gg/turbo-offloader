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

# The tests of offloader/__init__.py, and the whole runs.

import os
import subprocess
import sys
import unittest

from types import SimpleNamespace

import torch

from safetensors.torch import load_file, save_file

import helper

from test_minimax_h3_upscaler import File

import offloader

from offloader import adapter, lumina2

import comfy.text_encoders.z_image

from comfy import latent_formats, memory_management, model_management as mm, model_patcher
from comfy.cli_args import args
from comfy.ldm.lumina.model import NextDiT

CPU = torch.device("cpu")

# NOTE: Torch takes it for another device, which is how the tests have two.
OTHER = torch.device("cpu:0")


class Supports(helper.Test):
    def test(self):
        self.assertTrue(offloader.supports("any"))


class PreTorchInit(helper.Test):
    def init(self, **control):
        for name in "_available", "_vbar_ready":
            self.patch(offloader, name, False)

        for name, value in control.items():
            self.patch(sys.modules["comfy_aimdo.control"], name, value)

        offloader.pre_torch_init()

        self.assertTrue(offloader.available())

        return offloader._vbar_ready

    def test(self):
        calls = []

        def init(result):
            return lambda **options: calls.append(options) or result

        for result in True, False:
            self.assertEqual(self.init(init=init(result),
                                       set_log_warning=lambda: calls.append("warning")), result)

        self.assertEqual(calls, [{"nvml_pressure": True}, "warning", {"nvml_pressure": True}])

        self.assertFalse(self.init(init=None))

    def test_torch(self):
        """It comes before torch, whose import takes seconds: nothing may ask for it."""
        code = "import sys, offloader; offloader.pre_torch_init(); print('torch' in sys.modules)"

        value = subprocess.run([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True,
                               check=True).stdout

        self.assertEqual(value.strip(), "False")


class Available(helper.Test):
    def test(self):
        for value in False, True:
            self.patch(offloader, "_available", value)

            self.assertEqual(offloader.available(), value)


class DirectLoad(helper.Test):
    class Net(torch.nn.Module):
        """A model whose last layer shares the weight of its first, as a text encoder does."""

        def __init__(self):
            super().__init__()

            self.input, self.norm, self.output = (torch.nn.Linear(4, 4, bias=False)
                                                  for _ in range(3))

        def tie_weights(self):
            self.output.weight = self.input.weight

    def test(self):
        folder = self.folder()

        sd = {name + ".weight": helper.noise(4, 4, seed=len(name)) for name in ("input", "norm")}

        for name, tensor in sd.items():
            save_file({name: tensor}, os.path.join(folder, name + ".safetensors"))

        net = self.Net().to("meta")

        self.assertTrue(offloader._direct_load(net, folder, CPU))

        self.same(dict(net.named_parameters()), sd)

        self.assertIs(net.output.weight, net.input.weight)

        net = torch.nn.ModuleDict({"input": torch.nn.Linear(4, 4)})

        self.assertTrue(offloader._direct_load(net, folder, CPU))

        self.same(net.input.weight.data, sd["input.weight"])

    def test_error(self):
        """The model stays as it was."""
        net, folder = torch.nn.Linear(2, 2), self.folder()

        self.assertFalse(offloader._direct_load(net, folder, CPU))

        save_file({"weight": torch.zeros(3, 3)}, os.path.join(folder, "a.safetensors"))

        self.assertFalse(offloader._direct_load(net, folder, CPU))

        self.assertEqual(net.weight.shape, (2, 2))

    def bench(self):
        folder, net = self.folder(), self.Net()

        save_file({"input.weight": helper.noise(4, 4)}, os.path.join(folder, "a.safetensors"))

        return lambda: offloader._direct_load(net, folder, CPU)


class Loads(helper.Test):
    """What a load changes for the whole process is put back after the test."""

    def setUp(self):
        self.enterContext(torch.inference_mode())

        self.patch(args, "bf16_unet", False)
        self.patch(mm, "cpu_state", mm.cpu_state)
        self.patch(mm, "current_loaded_models", [])
        self.patch(model_patcher, "CoreModelPatcher", model_patcher.ModelPatcher)
        self.patch(memory_management, "aimdo_enabled", False)

        self.mode("comfy")

    def mode(self, name):
        """How a model runs on the CPU: "comfy" in fp32, "stream" from its file."""
        os.environ["OFFLOADER_CPU_MODE"] = name

        self.addCleanup(os.environ.pop, "OFFLOADER_CPU_MODE", None)


class PrepareOffload(Loads):
    def test_cpu(self):
        """A model runs from its file when the RAM can't hold it, or when asked to."""
        ops = comfy.ops

        whole  = CPU, torch.float32,  False, None,          ops.disable_weight_init
        stream = CPU, torch.bfloat16, True,  torch.float32, ops.manual_cast

        for mode, fits, expected in ("", True, whole), ("", False, stream), \
                ("comfy", False, whole), ("stream", True, stream):
            self.mode(mode)

            value = offloader._prepare_offload("cpu", torch.bfloat16, lambda: fits)

            self.assertEqual(value, (*expected, False, adapter.build_patcher))

            self.assertEqual(args.bf16_unet, expected is stream)

    def test_gpu(self):
        device, guards = torch.device("cuda:1"), []

        self.patch(adapter, "set_device", torch.device)
        self.patch(adapter, "manual_cast_dtype", lambda dtype, device: torch.float16)
        self.patch(adapter, "pick_operations", lambda *args: args)
        self.patch(adapter, "install_pin_rollback_guard", lambda: guards.append(1))

        for ready, enabled in (False, True), (True, False), (True, True):
            self.patch(offloader, "_vbar_ready", ready)
            self.patch(adapter, "enable_vbar", lambda device: enabled)

            vbar = ready and enabled

            self.assertEqual(
                offloader._prepare_offload("cuda:1", torch.bfloat16, None),
                (device, torch.bfloat16, False, torch.float16,
                 (torch.bfloat16, torch.float16, device), vbar,
                 adapter.build_dynamic_patcher if vbar else adapter.build_patcher))

        self.assertEqual(guards, [1])


def run(pipe, generate=None, **options):
    """A generation, as the runner makes it."""
    offloader.prepare(pipe)

    try:
        return (generate or type(pipe).__call__)(pipe, **options)
    finally:
        offloader.reclaim(pipe)


def generate(pipe, prompt="a cat", steps=2, seed=0, output="pt"):
    return pipe(prompt, height=32, width=48, num_inference_steps=steps, guidance_scale=0,
                max_sequence_length=16, generator=torch.Generator().manual_seed(seed),
                output_type=output).images


class Pipes(Loads):
    """A tiny Z-Image, through diffusers' pipeline."""

    def setUp(self):
        super().setUp()

        self.model = self.folder()

        helper.z_image(self.model)

    def load(self, device="cpu", change=None, **options):
        """Loads it with the offloader, as an engine does. change(pipe) is made to what diffusers
        loads."""
        import diffusers

        class Pipeline(diffusers.ZImagePipeline):
            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                pipe = super().from_pretrained(*args, **kwargs)

                if change:
                    change(pipe)

                return pipe

        return offloader.load_pipe(self.model, torch.bfloat16, Pipeline,
                                   diffusers.ZImageTransformer2DModel, device, **options)

    def expected(self, change=lambda pipe: None, **options):
        """What diffusers alone gives."""
        import diffusers

        pipe = diffusers.ZImagePipeline.from_pretrained(self.model, torch_dtype=torch.float32)

        change(pipe)

        return generate(pipe, **options)

    def close(self, value, expected):
        self.assertEqual((value.dtype, value.shape), (expected.dtype, expected.shape))

        # NOTE: ComfyUI's attention and rotations don't round as diffusers' do.
        self.assertLess((value - expected).abs().max(), 5e-4)

    def lora(self):
        """A LoRA file, and the same change made to a pipeline."""
        down, up = helper.noise(2, 32), helper.noise(32, 2, seed=1)

        path = os.path.join(self.folder(), "a.safetensors")

        save_file({"transformer.layers.0.attention.to_q.lora_%s.weight" % name: tensor
                   for name, tensor in (("down", down), ("up", up))}, path)

        def change(pipe):
            pipe.transformer.layers[0].attention.to_q.weight.data += up @ down

        return path, change


class LoadPipe(Pipes):
    def test(self):
        """The image that diffusers gives, whole in the RAM or streamed, with a LoRA or not."""
        path, change = self.lora()

        plain, changed = self.expected(), self.expected(change)

        self.assertGreater((plain - changed).abs().max(), 5e-3)

        for mode in "comfy", "stream":
            self.mode(mode)

            self.close(generate(self.load()), plain)

            self.close(generate(self.load(lora_files=[(path, 1.0)])), changed)

    def test_folder(self):
        """A pipeline can name another folder for its transformer."""
        import diffusers

        os.rename(os.path.join(self.model, "transformer"), os.path.join(self.model, "other"))

        folders = []

        self.patch(adapter, "cpu_fits_full_load", lambda *args: folders.append(args) or True)
        self.patch(diffusers.ZImagePipeline, "transformer_folder", "other")

        self.mode("")

        with self.assertRaises(OSError):
            self.load()

        self.assertEqual(folders, [(self.model, "other")])

    def test_missing(self):
        """Weights that the model has no place for are left out."""
        for name in "transformer", "text_encoder":
            folder = os.path.join(self.model, name)

            save_file({"unknown.weight": torch.zeros(1)}, os.path.join(folder, "b.safetensors"))

        self.mode("stream")

        self.close(generate(self.load()), self.expected())

    def test_vbar(self):
        """On a GPU both models are streamed, and the transformer reads ahead."""
        prefetched, built = [], []

        def build(model, **options):
            built.append(model)

            return adapter.build_patcher(model, **options)

        self.patch(adapter, "install_prefetch", prefetched.append)
        self.patch(offloader, "_prepare_offload", lambda *args: (
            CPU, torch.bfloat16, False, torch.float32, comfy.ops.manual_cast, True, build))

        # NOTE: The VAE has to compute in fp32 on a CPU, which a GPU has no use for.
        pipe = self.load(change=lambda pipe: pipe.vae.to(torch.float32))

        self.assertEqual(prefetched, [pipe.transformer])

        self.assertEqual(built, [pipe.transformer, pipe.text_encoder])

        self.close(generate(pipe), self.expected())

    def test_mac(self):
        """On a Mac the weights go straight to the device, where the text encoder may not be."""
        self.mac(torch.float32)

    # NOTE: They keep the dtype of their file, bf16 where the pipeline is in fp16. A Mac takes it.
    @unittest.expectedFailure
    def test_mac_dtype(self):
        self.mac(torch.bfloat16)

    def mac(self, dtype):
        helper.z_image(self.model, dtype)

        loaded = []

        load = offloader._direct_load

        def direct(module, folder, device):
            loaded.append(os.path.basename(folder))

            return load(module, folder, device)

        self.patch(offloader, "_direct_load", direct)
        self.patch(mm, "is_device_mps", lambda device: True)

        for device, expected in (CPU, ["transformer", "text_encoder"]), (OTHER, ["transformer"]):
            self.patch(mm, "text_encoder_device", lambda: device)

            loaded.clear()

            pipe = self.load()

            self.assertEqual(loaded, expected)

            self.assertEqual(pipe._offloader_te_device, device)

            self.assertEqual(pipe._offloader_encoder.load_device, device)

            self.assertEqual(pipe.transformer.dtype, torch.float32)

            self.close(generate(pipe), self.expected())

    def test_alone(self):
        """A pipeline without a text encoder."""
        def change(pipe):
            pipe.text_encoder = None

        pipe = self.load(change=change)

        self.assertEqual([patcher.model for patcher in pipe._offloader_patchers],
                         [pipe.transformer])

    def bench(self):
        self.mode("stream")

        return self.load


class Patcher:
    """A patcher that writes down what is done with it."""

    def __init__(self, calls=None, name="", dynamic=True, size=10, **model):
        self.calls, self.name, self.dynamic, self.size = calls, name, dynamic, size

        self.model = SimpleNamespace(dynamic_pins={CPU: {"active": True}}, **model)

        self.load_device = CPU

    def is_dynamic(self):
        return self.dynamic

    def model_size(self):
        return self.size

    def pre_run(self):
        self.calls.append("run " + self.name)

    def detach(self, unpatch_all):
        self.calls.append(("detach " + self.name, unpatch_all))

        if self.name == "broken":
            raise RuntimeError()


class FinalizePipe(Loads):
    def finalize(self, patchers=(), load_device=CPU, cpu_stream=False, dtype=torch.float32,
                 **parts):
        """A pipeline made of these parts, its name and its attributes."""
        class Pipeline:
            _execution_device = "other"

        pipe = Pipeline()

        vars(pipe).update(parts)

        value = offloader._finalize_pipe(pipe, list(patchers), load_device, cpu_stream, dtype)

        self.assertIs(value, pipe)

        return pipe

    def record(self, calls, *names):
        """Has these functions write down what they are given."""
        for name in names:
            target = offloader if hasattr(offloader, name) else mm

            self.patch(target, name, lambda *args, name=name: calls.append((name, *args)))

    def test(self):
        pipe = self.finalize()

        self.assertEqual((type(pipe).__name__, pipe._execution_device), ("Pipeline", CPU))

        self.assertEqual((pipe._offloader_patchers, pipe._offloader_device), ([], CPU))

        self.assertEqual(pipe.safety_checker([1, 2]), ([1, 2], [False, False]))

    def test_vae(self):
        """It is placed, in fp32 when the models are streamed on a CPU. Its input takes its
        dtype."""
        class Vae(torch.nn.Linear):
            dtype = property(lambda self: self.weight.dtype)

            def encode(self, x, scale=1):
                return x * scale

            decode = encode

        for stream, dtype in (False, torch.bfloat16), (True, torch.float32):
            pipe = self.finalize(cpu_stream=stream, vae=Vae(1, 1).bfloat16(),
                                 audio_vae=Vae(1, 1).bfloat16())

            self.assertEqual((pipe.vae.dtype, pipe.audio_vae.dtype), (dtype, dtype))

            for call in pipe.vae.encode, pipe.vae.decode:
                self.same(call(torch.ones(1).half(), scale=2), torch.full((1,), 2, dtype=dtype))

                self.assertEqual(call("a", 2), "aa")

        # NOTE: ComfyUI's does it by itself.
        vae = object.__new__(adapter.ComfyVAE)

        vae.to, vae.decode, vae.encode = lambda *args, **kwargs: None, str, str

        self.assertEqual(self.finalize(vae=vae).vae.decode(1.0), "1.0")

    def test_disk(self):
        """A card that holds every model reads the weights straight from the disk."""
        need = 30 + mm.minimum_inference_memory()

        for free, dynamic, expected in (need, True, True), (need - 1, True, None), \
                (need, False, None):
            self.patch(mm, "get_free_memory", lambda device: free)

            patchers = [Patcher(size=10), Patcher(size=20, dynamic=dynamic)]

            self.finalize(patchers)

            self.assertEqual([patcher.model.dynamic_pins[CPU].get("fast_disk")
                              for patcher in patchers], [expected, expected])

    def test_encode(self):
        """A text encoder that sits on another device runs there, and what it gives comes back in
        the dtype of the transformer."""
        devices = []

        def encode(prompt, device=None):
            devices.append(device)

            return prompt

        pipe = self.finalize(dtype=torch.float16, _offloader_te_device=OTHER,
                             encode_prompt=encode)

        embeds, mask = torch.ones(1, 2), torch.ones(1, 2, dtype=torch.long)

        for prompt in embeds, mask, [embeds, None], (mask, embeds):
            def cast(value):
                return value.half() if value is embeds else value

            expected = cast(prompt) if isinstance(prompt, torch.Tensor) \
                else type(prompt)(map(cast, prompt))

            value = pipe.encode_prompt(prompt, device=CPU)

            self.assertIs(type(value), type(expected))

            self.same(value, expected)

        self.assertEqual(devices, [OTHER] * 4)

    def test_order(self):
        """Each model is loaded for its own part of the run, as ComfyUI's nodes do. A prompt that
        was encoded before loads none."""
        calls = []

        self.record(calls, "load_models_gpu", "node_teardown")

        encoder, other = Patcher(), Patcher()

        for name, patcher, first in ("a", encoder, [("load_models_gpu", [encoder])]), \
                ("b", None, []):
            pipe = self.finalize([other, encoder], _offloader_encoder=patcher, encode_prompt=(
                lambda prompt: calls.append(prompt) or prompt))

            for _ in range(2):
                self.assertEqual(pipe.encode_prompt(name), name)

            models = [other] if patcher else [other, encoder]

            self.assertEqual(calls, [*first, name, ("node_teardown",),
                                     ("load_models_gpu", models)])

            calls.clear()

    def test_latents(self):
        """A model that knows the memory its run takes is loaded once there is a latent."""
        shapes = []

        for factor in None, 2.0:
            pipe = self.finalize(
                transformer=SimpleNamespace(memory_usage_factor=factor,
                                            prepare_sampling=shapes.append),
                prepare_latents=lambda *shape: torch.zeros(shape))

            self.assertEqual(pipe.prepare_latents(1, 2).shape, (1, 2))

        self.assertEqual(shapes, [(1, 2)])

    def test_boundary(self):
        """The sampling is over when the VAE decodes, not when it encodes."""
        calls = []

        self.record(calls, "node_teardown", "_end_sampling")

        vae = object.__new__(adapter.ComfyVAE)

        vae.to, vae.decode, vae.encode = lambda *args, **kwargs: None, str, str

        pipe = self.finalize(vae=vae)

        pipe.vae.decode("")
        pipe.vae.encode("")

        self.assertEqual(calls, [("_end_sampling", pipe), ("node_teardown",)])


class ComfyModel(helper.Test):
    def test(self):
        for name in offloader._COMFY_MODELS:
            module = offloader._comfy_model(name)

            self.assertEqual(module.__name__, "offloader." + name)

            self.assertTrue(module.load)

        with self.assertRaisesRegex(ValueError, "no adapter for ComfyUI's model 'adapter'"):
            offloader._comfy_model("adapter")


class Pipeline:
    """A pipeline of Z-Image as short as one can be, on ComfyUI's latents."""

    size = 8, 12

    def __init__(self, transformer, scheduler, text_encoder=None, vae=None):
        self.transformer, self.scheduler = transformer, scheduler

        self.text_encoder, self.vae = text_encoder, vae

        if text_encoder:
            self.encode_prompt = lambda prompt: text_encoder.encode(prompt)

    def prepare_latents(self, seed):
        return helper.noise(1, 16, *self.size, seed=seed).to(self._execution_device)

    def __call__(self, prompt="a cat", steps=4, seed=0):
        context = self.encode_prompt(prompt)

        context = context.to(self._execution_device)

        latent = self.prepare_latents(seed)

        self.scheduler.set_timesteps(steps, device=latent.device)

        for timestep in self.scheduler.timesteps:
            velocity, = self.transformer([latent[0, :, None]], 1 - timestep[None], [context[0]])

            latent, = self.scheduler.step(-velocity[0].squeeze(1)[None], timestep, latent)

        return latent


class ComfyPipes(Loads):
    """A tiny Z-Image, as ComfyUI has it."""

    sizes = {}

    def setUp(self):
        from test_lumina2 import CONFIG

        super().setUp()

        config = {**CONFIG, "cap_feat_dim": 32, **self.sizes}

        helper.tiny_model(self, lumina2, config)

        helper.tiny_qwen3(self)

        # NOTE: In bf16 as the real one, which is how it is streamed.
        self.transformer = helper.save_model(self, NextDiT, dtype=torch.bfloat16, **config)

        self.text_encoder = helper.save_clip(self, comfy.text_encoders.z_image.te())

    def load(self, encoder={}, transformer={}, device="cpu", **options):
        """Loads it with the offloader, as an engine does."""
        return offloader.load_pipe_comfy(
            Pipeline, {"model": "lumina2", "file": self.transformer, "config": {}, **transformer},
            encoder if encoder is None else
            {"model": "lumina2", "file": self.text_encoder, **encoder},
            {"scheduler": adapter.FlowSampler("euler", "simple", 3.0)}, torch.bfloat16, device,
            **options)

    def expected(self, prompt="a cat", steps=4, seed=0, lora=None):
        """What ComfyUI gives, with the nodes of its template."""
        sd = helper.original("comfy.sd")

        sampling = helper.original("comfy_extras.nodes_model_advanced")

        self.patch(sd, "detect_te_model", lambda state_dict: sd.TEModel.QWEN3_4B)

        model = sd.load_diffusion_model(self.transformer, {"dtype": torch.float32})

        if lora:
            model, _ = sd.load_lora_for_models(
                model, None, comfy.utils.load_torch_file(lora), 1.0, 0)

        model = sampling.ModelSamplingAuraFlow().patch_aura(model, 3.0)[0]

        clip = sd.load_clip([self.text_encoder], clip_type=sd.CLIPType.LUMINA2)

        cond = clip.encode_from_tokens_scheduled(clip.tokenize(prompt))

        latent = helper.original("comfy.sample").sample(
            model, helper.noise(1, 16, 8, 12, seed=seed), steps, 1.0, "euler", "simple", cond,
            cond, torch.zeros(1, 16, 8, 12), seed=seed, disable_pbar=True)

        return model.model.process_latent_in(latent)


class LoadPipeComfy(ComfyPipes):
    def test(self):
        """The latent that ComfyUI gives, whole in the RAM or streamed."""
        expected = self.expected()

        for mode in "comfy", "stream":
            self.mode(mode)

            self.assertLess((run(self.load()) - expected).abs().max(), 1e-4)

    def test_lora(self):
        """A LoRA, whose names the engine can add to."""
        path = os.path.join(self.folder(), "a.safetensors")

        def save(name):
            save_file({"%s.lora_%s.weight" % (name, side): helper.noise(*shape) * 0.1
                       for side, shape in (("down", (2, 256)), ("up", (256, 2)))}, path)

            return path

        layer = "diffusion_model.layers.0.attention.out"

        expected = self.expected(lora=save(layer))

        self.assertGreater((expected - self.expected()).abs().max(), 1e-3)

        names = {"lora_names": lambda keys: {"other": keys[layer]}}

        for name, options in (layer, {}), ("other", names):
            value = run(self.load(transformer=options, lora_files=[(save(name), 1.0)]))

            self.assertLess((value - expected).abs().max(), 1e-4)

    def test_fits(self):
        """Both files count in the RAM it takes, twice as they are in fp32."""
        size = os.path.getsize(self.transformer)

        both = size + os.path.getsize(self.text_encoder)

        self.mode("")

        for total, encoder, streamed in (both, {}, False), (size, {}, True), (size, None, False):
            self.patch(mm, "get_total_memory", lambda device: total * 2 / 0.85 + 1)

            self.load(encoder)

            self.assertEqual(args.bf16_unet, streamed)

    def test_parts(self):
        """The text encoder is where ComfyUI has it, in the dtype it is asked for."""
        TextEncoder, dtypes = lumina2.TextEncoder, []

        self.patch(lumina2, "TextEncoder",
                   lambda path, **options: dtypes.append(options) or TextEncoder(path))

        self.load()

        pipe = self.load({"dtype": torch.bfloat16})

        self.assertEqual(dtypes, [{}, {"dtype": torch.bfloat16}])

        encoder = pipe.text_encoder.patcher

        self.assertEqual((pipe._offloader_encoder, pipe._offloader_te_device),
                         (encoder, encoder.load_device))

        self.assertEqual(pipe._offloader_patchers[1:], [encoder])

        pipe = self.load(None)

        self.assertEqual((len(pipe._offloader_patchers), pipe.text_encoder), (1, None))

    def test_unexpected(self):
        sd = {name: tensor.clone() for name, tensor in load_file(self.transformer).items()}

        save_file({**sd, "unknown.weight": torch.zeros(1)}, self.transformer)

        self.assertEqual(run(self.load()).shape, (1, 16, 8, 12))

    def bench(self):
        return self.load


class ComfyVae(helper.Test):
    def test(self):
        self.patch(adapter, "ComfyVAE", lambda *args: args)

        self.assertEqual(offloader.comfy_vae("a", {"z_dim": 16}), ("a", {"z_dim": 16}))


class ComfyLatentUpscaler(File, helper.Test):
    def test(self):
        value = offloader.comfy_latent_upscaler(self.save())(helper.noise(1, 24, 1, 2, 2), 64, 32)

        self.assertEqual(value.shape, (1, 24, 1, 2, 4))


class ComfySampler(helper.Test):
    def test(self):
        """The sampling that ComfyUI has for the model, or the shift of its template."""
        models = helper.original("comfy.supported_models")

        for name, config, options, expected in \
                ("moss_image", models.MOSSImage, {}, {}), \
                ("qwen_image", models.QwenImage, {}, {}), \
                ("qwen_image", models.QwenImage, {"shift": 3.1}, {"shift": 3.1}), \
                ("seedvr2", models.SeedVR2, {}, {}), \
                ("minimax_h3", models.MiniMaxH3, {}, {}):
            settings = {"multiplier": 1000, "shift": 1.0, **config.sampling_settings, **expected}

            value = offloader.comfy_sampler(name, "euler", "beta", **options)

            original = adapter.FlowSampler("euler", "beta", settings["shift"],
                                           settings["multiplier"])

            for sampler in value, original:
                sampler.set_timesteps(4)

            self.same((value.sigmas, value.timesteps), (original.sigmas, original.timesteps))


class Preview(helper.Test):
    def check(self, name, latent, *tokens, size=(96, 64)):
        """Checks the preview of a latent and of its tokens against ComfyUI's."""
        latent_format = getattr(latent_formats, name)()

        original = helper.original("latent_preview").Latent2RGBPreviewer(
            latent_format.latent_rgb_factors, latent_format.latent_rgb_factors_bias,
            latent_format.latent_rgb_factors_reshape)

        expected = original.decode_latent_to_preview(latent)

        for clean in latent, *tokens:
            value = offloader.preview(name, clean, *size)

            self.assertEqual((value.size, value.mode), (expected.size, "RGB"))

            difference = (torch.frombuffer(bytearray(value.tobytes()), dtype=torch.uint8).int()
                          - torch.frombuffer(bytearray(expected.tobytes()), dtype=torch.uint8)
                          .int())

            # NOTE: The last bit of a float can change the value of a pixel.
            self.assertLessEqual(difference.abs().max(), 1)

    def test(self):
        latent = helper.noise(1, 16, 8, 12)

        cells = latent.flatten(2).transpose(1, 2)

        patches = latent.view(1, 16, 4, 2, 6, 2).permute(0, 2, 4, 1, 3, 5).reshape(1, 24, 64)

        self.check("Flux", latent, cells, patches, patches[0].bfloat16().float())

        self.check("Wan21", helper.noise(1, 16, 1, 8, 12))

    def test_patches(self):
        """A latent whose channels are patches, in the order of its model."""
        latent = helper.noise(1, 128, 4, 6)

        tokens = latent.flatten(2).transpose(1, 2)

        self.check("Flux2", latent, tokens)

        ordered = tokens.view(1, 24, 32, 2, 2).permute(0, 1, 3, 4, 2).reshape(1, 24, 128)

        value = offloader.preview("Ideogram46", ordered, 96, 64)

        self.assertEqual(value.tobytes(), offloader.preview("Flux2", tokens, 96, 64).tobytes())

    def test_grid(self):
        """Tokens are laid out in the grid nearest to the image's shape."""
        for size, expected in ((96, 64), (6, 4)), ((64, 96), (4, 6)), ((100, 1), (24, 1)):
            self.assertEqual(offloader.preview("Flux", torch.zeros(1, 24, 16), *size).size,
                             expected)

    def bench(self):
        clean = helper.noise(1, 1024, 64)

        return lambda: offloader.preview("Flux", clean, 512, 512)


class Prepare(helper.Test):
    def test(self):
        calls = []

        self.patch(model_patcher.PromptModelTracker, "add",
                   lambda self, patchers: calls.append(("use", patchers)))
        self.patch(mm, "load_models_gpu", lambda patchers: calls.append(("load", patchers)))

        offloader.prepare(SimpleNamespace())

        self.assertEqual(calls, [])

        patchers = [Patcher(calls, "a"), Patcher(calls, "b")]

        offloader.prepare(SimpleNamespace(_offloader_patchers=patchers,
                                          _offloader_encoder=patchers[1]))

        self.assertEqual(calls, [("use", patchers), ("load", patchers[:1]), "run a", "run b"])


class SamplingPatchers(helper.Test):
    def test(self):
        """Not the text encoder, nor a model that is loaded once there is a latent."""
        models = [Patcher(), Patcher(), Patcher(memory_usage_factor=None),
                  Patcher(memory_usage_factor=2.0)]

        pipe = SimpleNamespace(_offloader_patchers=models)

        self.assertEqual(offloader._sampling_patchers(pipe), models[:3])

        pipe._offloader_encoder = models[0]

        self.assertEqual(offloader._sampling_patchers(pipe), models[1:3])


class NodeTeardown(helper.Test):
    def test(self):
        """What ComfyUI does after each node, in the same order."""
        from comfy import model_prefetch

        calls = []

        models = [Patcher(), None, Patcher(dynamic=False)]

        names = ("cleanup_prefetch_queues", "reset_cast_buffers", "loaded_models",
                 "vbars_reset_watermark_limits", "cleanup_ephemeral_models")

        for name, target in zip(names, (model_prefetch, mm, mm,
                                        sys.modules["comfy_aimdo.model_vbar"], mm)):
            self.patch(target, name, lambda name=name: calls.append(name) or models)

        for enabled in False, True:
            self.patch(memory_management, "aimdo_enabled", enabled)

            self.assertEqual(calls, [])

            offloader.node_teardown()

        self.assertEqual(calls, list(names))

        with open(os.path.join(helper.COMFY, "execution.py"), encoding="utf-8") as f:
            original = f.read()

        places = [original.index("." + name + "()") for name in names]

        self.assertEqual(places, sorted(places))

        self.assertEqual([model.model.dynamic_pins[CPU]["active"] for model in models if model],
                         [False, True])

        # NOTE: It runs after an error too, which it can't hide with its own.
        self.patch(mm, "loaded_models", None)

        offloader.node_teardown()


class EndSampling(helper.Test):
    def test(self):
        calls = []

        self.patch(offloader, "node_teardown", lambda: calls.append(1))

        patchers = [Patcher(current_patcher=1), Patcher()]

        offloader._end_sampling(SimpleNamespace(_offloader_patchers=patchers))

        self.assertIsNone(patchers[0].model.current_patcher)

        self.assertFalse(hasattr(patchers[1].model, "current_patcher"))

        self.assertEqual(calls, [1])


class Reclaim(helper.Test):
    def test(self):
        calls = []

        self.patch(offloader, "_end_sampling", lambda pipe: calls.append("end"))
        self.patch(mm, "free_memory", lambda *args: calls.append(args))
        self.patch(mm, "soft_empty_cache", lambda: calls.append("empty"))

        prompt = SimpleNamespace(end=lambda: calls.append("prompt"))

        offloader.reclaim(SimpleNamespace(_offloader_prompt=prompt))

        self.assertEqual(calls, [])

        free = mm.minimum_inference_memory(), CPU

        pipe = SimpleNamespace(_offloader_patchers=[1])

        for options, expected in ({}, ["end", "empty"]), \
                ({"_offloader_device": CPU, "_offloader_prompt": prompt},
                 ["end", free, "empty", "prompt"]):
            vars(pipe).update(options)

            offloader.reclaim(pipe)

            self.assertEqual(calls, expected)

            calls.clear()

        # NOTE: A GPU that ran out of memory may not even say what it has left.
        self.patch(mm, "free_memory", None)

        offloader.reclaim(pipe)

        self.assertEqual(calls, ["end", "prompt"])


class Release(helper.Test):
    def test(self):
        calls = []

        offloader.release(SimpleNamespace())

        offloader.release(SimpleNamespace(_offloader_patchers=[
            Patcher(calls, "broken"), Patcher(calls, "a")]))

        self.assertEqual(calls, [("detach broken", True), ("detach a", True)])


#--------------------------------------------------------------------------------------------------
# Whole runs
#--------------------------------------------------------------------------------------------------

class RunWhole(Pipes):
    """Runs of a pipeline that stays loaded, as the runner makes them."""

    name, steps = "comfy", 4

    def start(self):
        self.mode(self.name)

        return self.load()

    def test(self):
        pipe = self.start()

        for options in {}, {"seed": 1}, {"prompt": "a"}:
            self.close(run(pipe, generate, **options), self.expected(**options))

        offloader.release(pipe)

    def test_again(self):
        """The prompt is encoded once, and nothing is loaded twice."""
        pipe, calls = self.start(), []

        pipe.text_encoder.register_forward_hook(lambda *args: calls.append("encode"))

        first = run(pipe, generate)

        self.assertEqual(calls, ["encode"])

        for patcher in pipe._offloader_patchers:
            self.patch(patcher, "load", lambda *args, **kwargs: calls.append("load"))

        self.same(run(pipe, generate), first)

        self.assertEqual(calls, ["encode"])

    def test_memory(self):
        """A VAE that runs out of memory goes on with smaller tiles."""
        pipe = self.start()

        forward, calls = pipe.vae.decoder.forward, []

        pipe.vae.tile_latent_min_size, pipe.vae.tile_sample_min_size = 12, 24

        def decode(x, *args):
            calls.append(tuple(x.shape[2:]))

            if len(calls) == 1:
                raise mm.OOM_EXCEPTION()

            return forward(x, *args)

        pipe.vae.decoder.forward = decode

        value = run(pipe, generate)

        self.assertEqual(calls[0], (16, 24))

        self.assertGreater(len(calls), 2)

        # NOTE: The tiles don't see all of the picture.
        self.assertLess((value - self.expected()).abs().mean(), 0.05)

    def test_error(self):
        """The next run is as good after one that failed."""
        pipe = self.start()

        forward = pipe.transformer.forward

        pipe.transformer.forward = None

        with self.assertRaises(TypeError):
            run(pipe, generate)

        pipe.transformer.forward = forward

        self.close(run(pipe, generate), self.expected())

    def bench(self):
        pipe, seeds = self.start(), iter(range(100))

        return lambda: run(pipe, generate, steps=self.steps, seed=next(seeds))


class RunStreamed(RunWhole):
    """The same, the weights read from their file at each step."""

    name = "stream"

    def test_weights(self):
        """None of them is copied to the RAM."""
        pipe = self.start()

        weight = pipe.transformer.layers[0].attention.to_q.weight

        address = weight.data_ptr()

        run(pipe, generate)

        self.assertEqual((weight.data_ptr(), weight.dtype), (address, torch.bfloat16))


class RunLonger(RunStreamed):
    """What four more steps cost."""

    steps = 8


class RunComfy(ComfyPipes):
    def test(self):
        """Several runs of ComfyUI's models: each as good as the first."""
        pipe = self.load()

        for options in {}, {"seed": 1}, {"prompt": "a", "steps": 2}, {}:
            self.assertLess((run(pipe, **options) - self.expected(**options)).abs().max(), 1e-4)

        offloader.release(pipe)

    def bench(self):
        pipe = self.load()

        return lambda: run(pipe)
