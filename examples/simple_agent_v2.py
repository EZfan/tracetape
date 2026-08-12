"""Variant of simple_agent that diverges at the second tool call.

It calls ``read_file("src/cache_utils.py")`` instead of ``src/cache.py``, so:

  * ``tt replay demo -- python examples/simple_agent_v2.py``  -> ReplayMismatch
  * ``tt diff demo demo_v2``                                  -> INPUT_DIVERGENCE

Used by the CLI mismatch test and the diff demo.
"""

from __future__ import annotations

from tracetape import VCR

vcr = VCR("demo")


@vcr.tool
def search(query: str) -> str:
    return f"result for {query}"


@vcr.tool
def read_file(path: str) -> str:
    return f"contents of {path}"


def main() -> None:
    with vcr.run():
        search("cache eviction policy")
        read_file("src/cache_utils.py")  # diverges from simple_agent.py


if __name__ == "__main__":
    main()
