"""``tt diff A B`` implementation."""

from __future__ import annotations

import sys

from ..diff import compare
from ..storage import JsonlStore

HELP = """\
usage: tt diff A B [--format json|text]

Compare two recorded runs structurally and locate the first behavioral
divergence (control-flow / input / observation / decision / error).
"""


def run_diff_cli(args: list[str]) -> int:
    fmt = "text"
    outcome_only = False
    names: list[str] = []
    i = 0
    while i < len(args):
        a = args[i]
        if a in ("-h", "--help"):
            sys.stdout.write(HELP)
            return 0
        if a == "--outcome":
            outcome_only = True
            i += 1
            continue
        if a == "--format":
            if i + 1 >= len(args):
                sys.stderr.write("tt diff: --format requires a value (json|text)\n")
                return 2
            fmt = args[i + 1]
            i += 2
            continue
        names.append(a)
        i += 1

    if len(names) < 2:
        sys.stderr.write("tt diff: needs two run names (tt diff A B)\n")
        sys.stderr.write(HELP)
        return 2

    a_name, b_name = names[0], names[1]
    store = JsonlStore(".tracetape")
    try:
        run_a = store.load(a_name)
        run_b = store.load(b_name)
    except FileNotFoundError as e:
        sys.stderr.write(f"tt diff: {e}\n")
        return 1

    report = compare(a_name, run_a, b_name, run_b)
    if fmt == "json":
        print(report.to_json())
    elif fmt == "text":
        if outcome_only:
            print(report.render_axes(), end="")
        else:
            print(report.render_text(), end="")
    else:
        sys.stderr.write(f"tt diff: unknown --format {fmt!r} (use json|text)\n")
        return 2
    return 0 if report.is_clean else 1
