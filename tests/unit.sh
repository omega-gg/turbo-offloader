#!/bin/sh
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
set -e

#--------------------------------------------------------------------------------------------------
# Settings
#--------------------------------------------------------------------------------------------------

coverage_version="7.18.1"

pyflakes_version="4.1.0"

# NOTE: ComfyUI's originals import these two, which the install doesn't have.
torchsde_version="0.2.6"

trampoline_version="0.1.2"

#--------------------------------------------------------------------------------------------------
# Functions
#--------------------------------------------------------------------------------------------------

# A path as Python reads it (a Windows one under Git Bash).
getPath()
{
    if [ $os = "windows" ]; then cygpath -m "$1"; else echo "$1"; fi
}

checkCode()
{
    # NOTE: load_pipe imports torch before the adapter does, pyflakes finds it unused.
    if "$venv" -m pyflakes offloader/*.py tests/*.py tests/unit | \
       grep -v "^offloader/__init__.py.*'torch' imported but unused"; then

        exit 1
    fi
}

#--------------------------------------------------------------------------------------------------
# Syntax
#--------------------------------------------------------------------------------------------------

if [ $# -lt 1 -o $# -gt 2 ] \
   || [ "$1" != "test" -a "$1" != "coverage" -a "$1" != "bench" ]; then

    echo "Usage: unit <test | coverage | bench> [module]"
    echo ""
    echo "test:     runs the unit tests, without a GPU or a model, and measures what they cover"
    echo "coverage: checks what the last tests covered against tests/unit/coverage.tsv"
    echo "bench:    counts the instructions and the memory of each function, and checks them"
    echo "          against tests/unit/benchmark.tsv (Linux, valgrind)"
    echo ""
    echo "module: only the tests of that file, test_<module>.py"
    echo "        gpu has the ones that need a GPU, they only run when asked for"
    echo ""
    echo "examples:"
    echo "    unit test"
    echo "    unit test adapter"
    echo "    unit bench gpu"

    exit 1
fi

#--------------------------------------------------------------------------------------------------
# Configuration
#--------------------------------------------------------------------------------------------------

root="$(cd "$(dirname "$0")/.." && pwd)"

unit="$root/tests/unit"

results="$root/tests/results/unit"

case `uname` in
    MINGW*|MSYS*|CYGWIN*)
        os="windows"
        sky="$(cygpath -u "$SKY_PATH_BIN")/gg.omega"
        venv="$sky/turbo/.venv/Scripts/python"
        python="$sky/python/python"
        separator=";";;
    *)
        os="$(uname)"
        sky="$SKY_PATH_BIN/gg.omega"
        venv="$sky/turbo/.venv/bin/python"
        python="$sky/python/bin/python3"
        separator=":";;
esac

# NOTE: Checking the coverage needs no install, only a Python.
if [ ! -x "$python" ]; then python="python3"; fi
if [ ! -x "$venv"   ]; then venv="python3";   fi

tools="$results/tools-$coverage_version-$pyflakes_version-$torchsde_version"

# The commit of ComfyUI that our copy comes from.
commit="$(sed -n 's/^# *ComfyUI *\([0-9a-f]\{40\}\).*/\1/p' "$root/offloader/comfy/__init__.py")"

comfy="$results/ComfyUI-$commit"

# NOTE: The offloader is the one of this folder, the packages are the install's.
export PYTHONPATH="$(getPath "$root")$separator$(getPath "$unit")$separator$(getPath "$tools")"

export PYTHONSAFEPATH=1

export PYTHONDONTWRITEBYTECODE=1

# NOTE: The instruction counts have to be the same on each run.
export PYTHONHASHSEED=0

export HF_HUB_OFFLINE=1

# NOTE: torch's profiler, which measures the memory, says each time it starts.
export KINETO_LOG_LEVEL=99

export COVERAGE_RCFILE="$(getPath "$unit/coverage.ini")"

export COMFY_PATH="$(getPath "$comfy")"

# NOTE: The other tests give the same results on each machine, with a GPU or not.
if [ "$2" != "gpu" ]; then export CUDA_VISIBLE_DEVICES=-1; fi

#--------------------------------------------------------------------------------------------------
# Tools
#--------------------------------------------------------------------------------------------------

# NOTE: They stay out of the install.
if [ ! -d "$tools" ]; then

    "$python" -m pip install --quiet --no-deps --target "$(getPath "$tools")" \
              "coverage==$coverage_version" "pyflakes==$pyflakes_version" \
              "torchsde==$torchsde_version" "trampoline==$trampoline_version"
fi

if [ $1 != "coverage" -a ! -d "$comfy" ]; then

    rm -rf "$comfy.part"

    git init --quiet "$comfy.part"

    git -C "$comfy.part" fetch --quiet --depth 1 https://github.com/Comfy-Org/ComfyUI.git "$commit"

    git -C "$comfy.part" checkout --quiet FETCH_HEAD

    mv "$comfy.part" "$comfy"
fi

#--------------------------------------------------------------------------------------------------
# Run
#--------------------------------------------------------------------------------------------------

cd "$root"

if [ $1 = "test" ]; then

    checkCode

    COVERAGE_FILE="$(getPath "$results/data.$os")" \
    "$venv" -m coverage run -m unittest discover --buffer -s tests/unit -p "test_${2:-*}.py"

elif [ $1 = "coverage" ]; then

    export COVERAGE_FILE="$(getPath "$results/coverage")"

    "$venv" -m coverage combine --quiet --keep "$(getPath "$results")"/data.*
    "$venv" -m coverage html    --quiet -d "$(getPath "$results/html")"
    "$venv" -m coverage json    --quiet -o "$(getPath "$results/report.json")"

    "$venv" tests/unit/check.py "$(getPath "$results/report.json")" $2
else
    if [ "$2" != "gpu" ]; then

        # NOTE: The same code on each processor, where these libraries pick one for it, which
        #       changes the memory too. And one thread: several wait for each other in a loop,
        #       which is counted. Torch makes them whatever OMP_NUM_THREADS, not over the limit.
        export OMP_THREAD_LIMIT=1
        export ATEN_CPU_CAPABILITY=default
        export ONEDNN_MAX_CPU_ISA=AVX2
        export MKL_CBWR=COMPATIBLE
        export OPENBLAS_CORETYPE=Haswell
        export OPENBLAS_NUM_THREADS=1

        limit="0x10000000"

        GLIBC_TUNABLES="glibc.cpu.x86_rep_movsb_threshold=$limit"
        GLIBC_TUNABLES="$GLIBC_TUNABLES:glibc.cpu.x86_rep_stosb_threshold=$limit"
        GLIBC_TUNABLES="$GLIBC_TUNABLES:glibc.cpu.x86_non_temporal_threshold=$limit"

        export GLIBC_TUNABLES
    fi

    "$venv" tests/unit/bench.py "$(getPath "$results")" $2
fi
