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

# The tests of offloader/comfy/: the files copied from ComfyUI are identical to its own, and our
# __init__.py makes them a package of their own.

import glob
import importlib.util
import os
import re
import sys
import types

from unittest import mock

import helper

from offloader import comfy

ROOT = os.path.dirname(comfy.__file__)

# The one edit we make: an import that we have no use for, commented out below a comment of ours.
EDIT = re.compile(r"# \[turbo-offloader\] disabled for turboCLI:.*\n(?:# .*\n)*?"
                  r"# (import .*\n|from .* import .*\n)")


class Copy(helper.Test):
    def test(self):
        edited = []

        for path in glob.glob(os.path.join(ROOT, "**", "*.*"), recursive=True):
            name = os.path.relpath(path, ROOT).replace(os.sep, "/")

            if name == "__init__.py" or "__pycache__" in name:
                continue

            with self.subTest(name):
                files = []

                for root in ROOT, os.path.join(helper.COMFY, "comfy"):
                    # NOTE: git can change the line endings, not the rest.
                    with open(os.path.join(root, name), encoding="utf-8",
                              errors="surrogateescape") as f:
                        files.append(f.read())

                value, count = EDIT.subn(r"\1", files[0])

                edited += [name] * count

                self.assertTrue(value == files[1], "differs from ComfyUI's")

        self.assertEqual(sorted(edited), ["hooks.py", "lora.py"])


class Init(helper.Test):
    def load(self, aimdo):
        """Our __init__.py loaded a second time, comfy_aimdo installed or not."""
        modules = {name: None for name in sys.modules if name.startswith("comfy_aimdo.")}

        self.enterContext(mock.patch.dict(sys.modules, {**modules, "comfy_aimdo": aimdo}))

        del sys.modules["comfy"]

        spec = importlib.util.spec_from_file_location("copy", comfy.__file__)

        module = sys.modules["copy"] = importlib.util.module_from_spec(spec)

        spec.loader.exec_module(module)

        return module

    def test_name(self):
        aimdo = types.ModuleType("comfy_aimdo")

        module = self.load(aimdo)

        self.assertIs(sys.modules["comfy"], module)
        self.assertIs(sys.modules["comfy_aimdo"], aimdo)
        self.assertEqual(module.__name__, "comfy")

    def test_no_aimdo(self):
        self.load(None)

        import comfy_aimdo.model_vbar

        for name in "control", "host_buffer", "torch", "vram_buffer":
            self.assertIs(getattr(comfy_aimdo, name), sys.modules["comfy_aimdo." + name])

        # NOTE: ComfyUI asks it on Windows, whether there is a GPU or not.
        self.assertIsNone(comfy_aimdo.storage.fast_disk("model"))

    def test_imports(self):
        """Every part of comfy_aimdo that the copy imports has its stand-in."""
        names = set()

        for path in glob.glob(os.path.join(ROOT, "**", "*.py"), recursive=True):
            with open(path, encoding="utf-8") as f:
                names.update(re.findall(r"^\s*(?:import|from) (comfy_aimdo\.\w+)", f.read(), re.M))

        self.load(None)

        self.assertEqual({name for name in names if sys.modules.get(name) is None}, set())
