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
#
#   Re-points the line citations into ComfyUI from one tag to the next (resync.md, step 5): a line
# map of each mirrored file between the two trees, then every `<file>.py:N-M` and its `, :N-M`
# continuations re-pointed. A range that crosses a change, or whose text repeats elsewhere in the
# new file, is flagged for a read by hand rather than guessed. Prints old -> new; --apply writes.
#
#   Run:  python tests/cite_map.py <old ComfyUI> <new ComfyUI> [--apply] <file>...
#
#==================================================================================================

import difflib
import re
import sys

# NOTE: The files the offloader mirrors by line, as they are cited, and where they live.
FILES = {"sd.py": "comfy/sd.py", "model_base.py": "comfy/model_base.py",
         "model_detection.py": "comfy/model_detection.py",
         "supported_models.py": "comfy/supported_models.py",
         "model_management.py": "comfy/model_management.py",
         "model_sampling.py": "comfy/model_sampling.py", "samplers.py": "comfy/samplers.py",
         "sampler_helpers.py": "comfy/sampler_helpers.py", "lora.py": "comfy/lora.py",
         "main.py": "main.py", "nodes.py": "nodes.py"}

CITE = re.compile(r"(?<![\w/])(?:comfy/)?(" + "|".join(re.escape(n) for n in FILES)
                  + r")`?:(\d+)(?:-(\d+))?")
MORE = re.compile(r"(,\s*(?:and\s+)?|\s+and\s+):(\d+)(?:-(\d+))?")


def read(root, path):
    with open(root + "/" + path, encoding="utf-8") as f:
        return f.read().splitlines()


def line_map(a, b):
    """Each line of `a` that `b` keeps, by its number in both."""
    lines = {}
    for tag, i1, i2, j1, _ in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            lines.update((i1 + k + 1, j1 + k + 1) for k in range(i2 - i1))
    return lines


def remap(trees, name, start, end):
    """The range in the new tree, or None when it changed, split or lands on a repeated block."""
    a, b, lines = trees[name]
    new = [lines.get(n) for n in range(start, end + 1)]
    if None in new or new[-1] - new[0] != end - start:
        return None

    # NOTE: A block that repeats can map onto its twin: the old text must sit at one place.
    block = a[start - 1:end]
    if len(block) >= 3:
        hits = [i + 1 for i in range(len(b) - len(block) + 1) if b[i:i + len(block)] == block]
        if hits != [new[0]]:
            return None
    return new[0], new[-1]


def spans(text, match):
    """The citation's ranges as (start, end, first, last, ranged): its own and continuations."""
    found, end, current = [], match.end(), match
    while current:
        first, last = current.group(2), current.group(3)
        found.append((current.start(2), current.end(3 if last else 2), int(first),
                      int(last or first), last is not None))
        current = MORE.match(text, end)
        if current:
            end = current.end()
    return found


def main(old, new, paths, apply):
    trees = {}
    for name, path in FILES.items():
        a, b = read(old, path), read(new, path)
        trees[name] = (a, b, line_map(a, b))

    flagged = 0
    for path in paths:
        with open(path, encoding="utf-8", newline="") as f:
            text = f.read()
        edits = []
        for match in CITE.finditer(text):
            name, line = match.group(1), text.count("\n", 0, match.start()) + 1
            for s, e, first, last, ranged in spans(text, match):
                mapped = remap(trees, name, first, last)
                if mapped is None:
                    flagged += 1
                    print("FLAG %s:%d %s:%s" % (path, line, name, text[s:e]))
                    continue
                cited = "%d-%d" % mapped if ranged else "%d" % mapped[0]
                if cited != text[s:e]:
                    print("     %s:%d %s:%s -> %s" % (path, line, name, text[s:e], cited))
                    edits.append((s, e, cited))
        if apply and edits:
            for s, e, cited in reversed(edits):
                text = text[:s] + cited + text[e:]
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write(text)

    print("flagged:", flagged)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--apply"]
    if len(args) < 3:
        sys.exit("Usage: cite_map.py <old ComfyUI> <new ComfyUI> [--apply] <file>...")
    main(args[0], args[1], args[2:], "--apply" in sys.argv)
