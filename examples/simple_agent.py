"""A minimal tool-using "agent" for the CLI demo / smoke test (no LLM needed).

Run via the CLI so mode + run name come from the environment:

    tt record demo -- python examples/simple_agent.py
    tt replay demo -- python examples/simple_agent.py
"""

from __future__ import annotations

from tracetape import VCR

vcr = VCR("demo")  # mode + name read from TRACETAPE_MODE / TRACETAPE_RUN


@vcr.tool
def search(query: str) -> str:
    """Pretend to search a codebase."""
    return f"result for {query}"


@vcr.tool
def read_file(path: str) -> str:
    """Pretend to read a file."""
    return f"contents of {path}"


def main() -> None:
    with vcr.run():
        r1 = search("cache eviction policy")
        r2 = read_file("src/cache.py")
        answer = f"{r1} || {r2}"
        print("ANSWER:", answer)


if __name__ == "__main__":
    main()
