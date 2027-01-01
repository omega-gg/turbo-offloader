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

# Counts the instructions and the peak memory, Python's and torch's, of each function that the
# unit tests measure (the bench() of their class), and the instructions and the modules of each
# import of the offloader. Checks them against benchmark.tsv. A time varies from run to run, these
# don't. Needs valgrind.
#
# With gpu for the module, it measures the VRAM and the time of a run instead, against the
# benchmark-<gpu>.tsv of this GPU.
#
#   python bench.py <results folder> [module]

import contextlib
import ctypes
import fnmatch
import gc
import glob
import io
import os
import re
import subprocess
import sys
import tracemalloc
import unittest

from concurrent.futures import ThreadPoolExecutor

# NOTE: Before torch, as it prepares the GPU.
import helper

import torch

UNIT = os.path.dirname(os.path.abspath(__file__))

# {column: (percents, units)} that a value can change by, either way: one that went down has to be
# kept. They also move by a few allocations, as Python keeps small blocks to use them again.
COLUMNS = {"instructions": (5, 200000), "KiB": (5, 32), "torch KiB": (5, 8)}

COLUMNS_GPU = {"VRAM MiB": (5, 32), "us": (10, 0)}

# What the runner imports, {module: after}: our own share, what it had already is not counted.
STARTS = {"offloader": "os", "offloader.adapter": "torch"}

# Valgrind's own way to count a part of a program: what comes before goes ten times as fast.
COUNT = """
#include <valgrind/callgrind.h>

void start(void) { CALLGRIND_START_INSTRUMENTATION; CALLGRIND_ZERO_STATS; }

void stop(void) { CALLGRIND_DUMP_STATS; CALLGRIND_STOP_INSTRUMENTATION; }
"""

# NOTE: The same code on each processor, where these libraries pick one for it, and one thread:
#       several wait for each other in a loop, which is counted too. Torch makes them whatever
#       OMP_NUM_THREADS, not over the limit.
PROCESSOR = {
    "OMP_THREAD_LIMIT": "1",
    "ATEN_CPU_CAPABILITY": "default",
    "MKL_CBWR": "COMPATIBLE",
    "OPENBLAS_CORETYPE": "Haswell",
    "OPENBLAS_NUM_THREADS": "1",
    "GLIBC_TUNABLES": "glibc.cpu.x86_rep_movsb_threshold=0x10000000:"
                      "glibc.cpu.x86_rep_stosb_threshold=0x10000000:"
                      "glibc.cpu.x86_non_temporal_threshold=0x10000000"
}

# The modules of each process, one more has the others. Torch alone takes two minutes to load
# under valgrind.
SHARES = (("adapter",), ("offloader",), ("flux*", "ideogram4", "krea2", "lumina2"))


def classes(module="*"):
    """{module.Class: class} of the tests."""
    found = {}

    def visit(suite):
        for test in suite:
            if isinstance(test, unittest.TestSuite):
                visit(test)
            elif isinstance(test, helper.Test):
                found["%s.%s" % (type(test).__module__, type(test).__name__)] = type(test)

    visit(unittest.defaultTestLoader.discover(UNIT, "test_%s.py" % module))

    return {name.replace("test_", "", 1): found[name] for name in sorted(found)}


@contextlib.contextmanager
def ready(test):
    """The call a test measures, made twice already: what it keeps, imports or prepares is
    there."""
    case = test()

    case.setUp()

    try:
        call = case.bench()

        # NOTE: It runs at any time otherwise.
        gc.disable()

        with contextlib.redirect_stdout(io.StringIO()):
            call()
            call()

            gc.collect()

            yield call
    finally:
        case.doCleanups()


def memory(test):
    """The peak memory of a call in KiB, [Python's, torch's]."""
    with ready(test) as call:
        tracemalloc.start()
        call()
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()

        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                                    profile_memory=True) as profile:
            # NOTE: It misses the end of what was made before it starts, hence a first call.
            call()

            with torch.profiler.record_function("measured"):
                call()

    size = top = 0

    for event in sorted(profile.profiler.kineto_results.events(), key=lambda e: e.start_ns()):
        if event.name() == "measured":
            size = top = 0
        elif event.name() == "[memory]":
            size += event.nbytes()
            top   = max(top, size)

    return [peak // 1024, top // 1024]


def run(results, tests):
    """Counts a call of each, under valgrind."""
    count = ctypes.CDLL(library(results))

    for test in tests:
        with ready(test) as call:
            count.start()
            call()
            count.stop()


def valgrind(out, *args, **env):
    """Runs python under callgrind, its counts in the files out.1, out.2... Returns them."""
    for path in glob.glob(glob.escape(out) + "*"):
        os.remove(path)

    process = subprocess.run(
        ["valgrind", "--tool=callgrind", "--callgrind-out-file=" + out, "--instr-atstart=no",
         sys.executable, *args], env={**os.environ, **PROCESSOR, **env}, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, text=True)

    if process.returncode:
        raise RuntimeError(process.stderr)

    counts = []

    for index in range(1, len(glob.glob(glob.escape(out) + ".*")) + 1):
        with open("%s.%d" % (out, index)) as f:
            counts.append(int(re.search(r"^(?:totals|summary): (\d+)", f.read(), re.M)[1]))

    return counts


def module_of(name):
    return name.split(".")[-2]


def instructions(results, names):
    """{name: instructions} of the functions, in one process."""
    out = os.path.join(results, "callgrind-" + module_of(names[0]))

    return dict(zip(names, valgrind(out, __file__, results, FUNCTIONS=" ".join(names)),
                    strict=True))


def shares(names):
    """The names of each process."""
    left = list(names)

    for patterns in SHARES:
        share = [name for name in left
                 if any(fnmatch.fnmatch(module_of(name), pattern) for pattern in patterns)]

        left = [name for name in left if name not in share]

        yield share

    yield left


def start(results, name):
    """[instructions, modules] of an import, and 0 for torch's memory."""
    env = {"PYTHONPYCACHEPREFIX": os.path.join(results, "pycache"),
           "PYTHONDONTWRITEBYTECODE": ""}

    # NOTE: This one also compiles the code, which is not counted after.
    modules = subprocess.run(
        [sys.executable, "-c", "import sys, %s; before = len(sys.modules); import %s; "
                               "print(len(sys.modules) - before)" % (STARTS[name], name)],
        env={**os.environ, **env}, stdout=subprocess.PIPE, text=True, check=True).stdout

    count, = valgrind(os.path.join(results, "callgrind-start-" + name), "-c",
                      "import ctypes, %s; count = ctypes.CDLL(%r); count.start(); import %s; "
                      "count.stop()" % (STARTS[name], library(results), name), **env)

    return [count, int(modules.split()[-1]), 0]


def library(results):
    return os.path.join(results, "count.so")


def measure(results, module, tests):
    """{name: [instructions, KiB or modules, KiB of torch]}."""
    subprocess.run(["cc", "-shared", "-fPIC", "-o", library(results), "-x", "c", "-"],
                   input=COUNT, text=True, check=True)

    with ThreadPoolExecutor(os.cpu_count()) as pool:
        counts = [pool.submit(instructions, results, names) for names in shares(tests) if names]

        starts = {"start." + name: pool.submit(start, results, name)
                  for name in STARTS if module in ("*", "start")}

        counts = {name: value for share in counts for name, value in share.result().items()}

        starts = {name: value.result() for name, value in starts.items()}

    return {**{name: [counts[name], *memory(tests[name])] for name in tests}, **starts}


def compare(value, expected, columns):
    """What to say of a value: ok, FAIL, LOWER or NEW. One that is not judged has no number."""
    if expected is None:
        return "NEW"

    changes = [(now - int(before)) / max(int(before) * percents / 100, units)
               for now, before, (percents, units) in zip(value, expected, columns.values())
               if before != "-"]

    return "FAIL" if max(changes) > 1 else "LOWER" if min(changes) < -1 else "ok"


def check(results, file, columns, values):
    """Prints the values next to those of the file. Returns True when one changed."""
    path, rows = os.path.join(UNIT, file), []

    if os.path.exists(path):
        with open(path) as f:
            rows = [line.split("\t") for line in f.read().splitlines()[1:]]

    expected = {row[0]: row[1:] for row in rows if row[1] != "-"}

    failed = False

    for name, value in values.items():
        before = expected.get(name)
        state  = compare(value, before, columns)

        failed |= state != "ok"

        print("%-5s %-44s" % (state, name), *("%13d" % number for number in value), end="")

        if before:
            print("  ", *("-" if old == "-" else "%+.1f%%" % (now * 100 / max(int(old), 1) - 100)
                          for now, old in zip(value, before)), end="")

            # NOTE: What is not judged stays so.
            value = [old if old == "-" else now for now, old in zip(value, before)]

        expected[name] = value

        print()

    if failed:
        # NOTE: A change that is meant comes with its new values: this file takes the place of
        #       the one it was compared with. They don't go up otherwise.
        path = os.path.join(results, file)

        with open(path, "w", newline="\n") as f:
            for row in ["function", *columns], \
                    *([name, *value] for name, value in sorted(expected.items())), \
                    *(row for row in rows if row[1] == "-"):
                f.write("\t".join(map(str, row)) + "\n")

        print("\nFAIL: slower or heavier, LOWER: better, the value to keep, NEW: no value yet.\n"
              "The new values: %s" % path)

    return failed


def main(results, module="*"):
    if "FUNCTIONS" in os.environ:
        names = os.environ["FUNCTIONS"].split()
        tests = {}

        for name in dict.fromkeys(map(module_of, names)):
            tests.update(classes(name))

        run(results, [tests[name] for name in names])

        return 0

    if module == "gpu":
        import test_gpu

        name = torch.cuda.get_device_name().lower().replace(" ", "-")

        return check(results, "benchmark-%s.tsv" % name, COLUMNS_GPU, test_gpu.measure())

    tests = {name: test for name, test in classes(module).items() if test.bench}

    return check(results, "benchmark.tsv", COLUMNS, measure(results, module, tests))


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
