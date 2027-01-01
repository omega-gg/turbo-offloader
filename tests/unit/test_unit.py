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

# The unit tests themselves: every function of offloader/ has its test class and its benchmark.

import ast
import glob
import os

import bench
import helper

import offloader

UNIT = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(UNIT))


def functions(node, prefix=""):
    """The functions of a module, Sampler.step for the method of a class, also of a class that a
    function makes. Not the functions inside another, nor those that do nothing."""
    for child in node.body:
        if isinstance(child, ast.ClassDef):
            yield from functions(child, child.name + "_")
        elif isinstance(child, ast.FunctionDef):
            if not isinstance(child.body[0], ast.Pass):
                yield prefix + child.name

            for inner in ast.walk(child):
                if isinstance(inner, ast.ClassDef):
                    yield from functions(inner, inner.name + "_")


def class_name(function):
    """Edges for _edges, SamplerGetStep for Sampler_get_step."""
    return "".join(word[:1].upper() + word[1:] for word in function.split("_"))


def modules():
    """{module: the names of its test classes}, "offloader" for __init__.py."""
    found = {}

    for path in glob.glob(os.path.join(ROOT, "offloader", "*.py")):
        with open(path, encoding="utf-8") as f:
            names = {class_name(name) for name in functions(ast.parse(f.read()))}

        name = os.path.basename(path)[:-3]

        found[name.replace("__init__", "offloader")] = names

    return found


class Structure(helper.Test):
    def test_functions(self):
        """The test file of each module has a class for each of its functions."""
        tests = bench.classes()

        for module, names in modules().items():
            with self.subTest(module):
                self.assertEqual({name for name in names
                                  if "%s.%s" % (module, name) not in tests}, set())

    def test_checkout(self):
        # NOTE: The install has an offloader of its own.
        self.assertTrue(os.path.samefile(os.path.dirname(offloader.__file__),
                                         os.path.join(ROOT, "offloader")))

    def test_benchmarks(self):
        """Every function is measured, or named as one too small to be: the runs have them all."""
        with open(os.path.join(UNIT, "benchmark.tsv")) as f:
            rows = [line.split("\t") for line in f.read().splitlines()[1:]]

        measured = {row[0] for row in rows if row[1] != "-"}
        trivial  = {"%s.%s" % (row[0], name) for row in rows if row[1] == "-"
                    for name in row[2].split()}

        tests = {name: test.bench for name, test in bench.classes().items()}

        expected = {"%s.%s" % (module, name) for module, names in modules().items()
                    for name in names}

        self.assertEqual(expected - measured - trivial, set())

        # NOTE: And no row is left behind by a function that went away.
        self.assertEqual({name for name in trivial if tests.get(name, True)}, set())

        self.assertEqual({name for name in measured if not name.startswith("start.")},
                         {name for name, test in tests.items() if test})
