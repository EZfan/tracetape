"""File-operating agent for the stateful-fork / controlled-experiment demo.

Reads ``bug.txt``, decides whether to apply a real fix based on its content
plus a per-replica seed (``TRACETAPE_REPLICA``, set by the experiment runner so
each control/treatment replica is a FRESH live run with independent outcomes).
No LLM -> fully offline and reproducible in CI.

    tt record src --workspace . -- python examples/stateful_agent.py
    tt fork src --at 1 --replace-output fix.json -- python examples/stateful_agent.py
    tt experiment src --at 1 --replace-output fix.json --control 8 --treatment 8 -- python examples/stateful_agent.py
"""

from __future__ import annotations

import os
import random
from pathlib import Path

from tracetape import VCR

vcr = VCR("stateful")  # mode + name come from TRACETAPE_* env


@vcr.tool
def read_file(path: str) -> str:
    p = Path(path)
    return p.read_text() if p.exists() else ""


@vcr.tool
def write_file(path: str, content: str) -> str:
    Path(path).write_text(content)
    return "wrote"


@vcr.tool
def check_fixed(path: str) -> bool:
    return "FIXED" in Path(path).read_text()


def main() -> None:
    with vcr.run():
        bug = read_file("bug.txt")
        # If the observation was replaced (treatment fork), the read already
        # contains the FIXED hint -> always write a real fix.
        # Otherwise (control fork) the read is the original "bug" -> sometimes
        # the seeded agent fixes, sometimes not (demonstrates noise floor).
        if "FIXED" in bug:
            write_file("bug.txt", bug + "\n# fixed by treatment")
        else:
            rng = random.Random(int(os.environ.get("TRACETAPE_REPLICA", "0")))
            if rng.random() < 0.4:
                write_file("bug.txt", bug + "\nFIXED")
            else:
                write_file("bug.txt", bug + "\n# patched but not fixed")
        ok = check_fixed("bug.txt")
        if not ok:
            raise SystemExit(f"NOT_FIXED: {read_file('bug.txt')!r}")
        print(f"FIXED: {read_file('bug.txt')!r}")


if __name__ == "__main__":
    main()
