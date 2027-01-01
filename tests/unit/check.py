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

# Checks the coverage report of tests/unit.sh: every function called, and no module under its
# minimum in coverage.tsv (module, percents of the lines and branches). ComfyUI's copy counts as
# one module, "comfy": what the models that the tests run go through.
#
#   python check.py <report.json> [module]

import json
import os
import sys


def percents(files):
    """What is covered of the files, their lines and branches together."""
    def total(*names):
        return sum(file["summary"][name] for file in files for name in names)

    return total("covered_lines", "covered_branches") * 100 \
        / total("num_statements", "num_branches")


def main(report, only=None):
    with open(os.path.join(os.path.dirname(__file__), "coverage.tsv")) as f:
        minimums = dict(line.split("\t") for line in f.read().splitlines()[1:])

    with open(report) as f:
        files = json.load(f)["files"]

    modules = {}

    for path, file in sorted(files.items()):
        name = path.replace("\\", "/").removeprefix("offloader/")

        if name.startswith("comfy/") and name != "comfy/__init__.py":
            name = "comfy"
        elif name == "__init__.py":
            name = "offloader"

        modules.setdefault(name.removesuffix(".py"), []).append(file)

    failed = False

    for module, files in modules.items():
        if only not in (None, module):
            continue

        covered = percents(files)
        minimum = float(minimums.get(module, 100))

        # NOTE: The functions and lines of the copy are ComfyUI's to test.
        file = files[0] if module != "comfy" else {}

        uncalled = [name for name, function in file.get("functions", {}).items()
                    if function["summary"]["num_statements"]
                    and not function["summary"]["covered_lines"]]

        ok = covered >= minimum and not uncalled

        failed |= not ok

        print("%-4s %-40s %6.2f%% (%g)" % ("ok" if ok else "FAIL", module, covered, minimum))

        if uncalled:
            print("     never called: %s" % ", ".join(uncalled))

        if file.get("missing_lines"):
            print("     lines: %s" % ", ".join(map(str, file["missing_lines"])))

        if file.get("missing_branches"):
            print("     branches: %s" % ", ".join("%d-%d" % tuple(branch)
                                                  for branch in file["missing_branches"]))

    return failed


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
