# Contributing to TraceTape

Thank you for your interest in contributing! TraceTape is a small, focused project — here's how to help.

## Development Setup

```bash
git clone https://github.com/EZfan/tracetape.git
cd tracetape
pip install -e ".[dev]"
```

## Running Tests

```bash
pytest -q                    # full suite (139 tests)
pytest tests/test_fork.py    # specific module
python benchmark/bench.py    # benchmark (fidelity + accuracy gates)
```

## Code Style

- **Ruff** for linting and formatting: `ruff check . && ruff format .`
- Line length: 100
- Python 3.10+ (uses `from __future__ import annotations`)
- Core library has **zero runtime dependencies** — `openai` is optional

## Architecture Principles

1. **Simplicity first.** Minimum code that solves the problem correctly.
2. **Surgical changes.** Modify only what needs to be modified.
3. **No monkeypatching.** Explicit instrumentation via `@vcr.tool` / `vcr.openai()`.
4. **File-first.** JSONL + content-addressed blobs. No database.
5. **Conservative claims.** "First observed divergence", never "root cause".

## Pull Request Checklist

- [ ] Tests pass: `pytest -q`
- [ ] Lint passes: `ruff check . && ruff format --check .`
- [ ] New features have tests
- [ ] No new runtime dependencies in the core library
- [ ] Commit messages are descriptive

## Reporting Issues

Please include:
- TraceTape version (`tt --version`)
- Python version
- OS
- Minimal reproduction (a small agent script + the `tt` command that fails)
- The full error output

## License

By contributing, you agree that your contributions are licensed under the MIT License.
