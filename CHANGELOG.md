# Changelog

## [0.6.2] — 2026-12-30

- **Cloud-API proxy fixes** (PR #7): smart upstream URL joining (no `/v1/v1/...` when bases
  end in `/v1`); inherit `OPENAI_BASE_URL` / `ANTHROPIC_BASE_URL` as upstream defaults when
  CLI flags are omitted; forward live requests with real query strings (redact only in stored
  metadata); force `Accept-Encoding: identity` and decompress gzip upstream responses for
  readable cassettes; redact response headers and non-SSE bodies in `events.jsonl` while
  preserving numeric `usage` / `total_tokens`.

## [0.6.1] — 2026-12-30

- **Real pydantic-ai + `tt run` E2E** (PR #6): `examples/pydantic_ai_agent.py` runs a real
  `pydantic_ai.Agent` against an OpenAI-compatible model via `tt run` (proxy LLM cassettes +
  `vcr.pydantic_ai` tool record/replay). Fixes for combined proxy + in-process VCR: attach to
  an existing cassette instead of wiping it, per-kind replay engines, and non-finalizing VCR
  writers when the proxy owns the manifest.
- **PyPI Trusted Publishing** (PR #6): `.github/workflows/publish.yml` publishes sdist/wheel on
  GitHub Release with OIDC (`pypa/gh-action-pypi-publish`).
- **Project URLs** (PR #6): `pyproject.toml` `[project.urls]` for Homepage, Repository, and Issues.
- **Retention & redaction hardening** (PR #5): zero-clutter retention policy; token-count fields
  no longer over-redacted; expanded e2e workflow coverage.
- **`tt run` / `tt proxy`** (PR #4): zero-dependency LLM HTTP proxy + `OPENAI_BASE_URL` injection.

## [0.6.0] — 2026-12-30

- **Pytest plugin & import** (PR #1): `pytest --tracetape`, external JSONL/ATIF
  `tt import`, `tt diagnose` counterfactual sensitivity scan, hygiene fixes.
- **OpenAI streaming & Anthropic** (PR #2): `stream=True` record/replay for OpenAI Chat
  Completions and Responses API; `openai>=3` / `httpx2` transport; `vcr.anthropic(client)`
  (`tracetape[anthropic]` extra).
- **Pydantic AI tools** (PR #3): `vcr.pydantic_ai(...)` capability for
  `pydantic_ai.Agent` — record/replay tool calls with optional side-effect blocking during
  record (`tracetape[pydantic-ai]` extra; targets `pydantic/pydantic-ai#13115`).

## v0.5.0 (2026-08-14)
- **Counterfactual sensitivity diagnosis**: `diagnose/` package (candidate extraction
  via `match_key` alignment, budgeted screening, top-K confirmation with paired
  bootstrap CI), conservative report wording, artifact persistence under
  `.tracetape/diagnoses/`.
- Intervention alignment distinct from structural LCS diff alignment.
- v0.4.2 correctness fixes bundled (render_text, deep fingerprint,
  `ContractMismatchError`, MaxValue bootstrap p95 CI, recursive redaction).
- 139 tests.

## v0.4.2 (2026-08-14)
- **Correctness closure**: `render_text` delta formatting, deep structural
  fingerprint for contracts, `ContractMismatchError` with exit code 2,
  MaxValue policy bootstrap p95 CI, recursive redaction through nested dicts.
- `tt baseline` / `tt regress` CLI wired to `baseline.py`.
- 125+ tests.

## v0.4.1 (2026-08-13)
- **Distributional regression hardening**: baseline immutability, contract
  fingerprint mismatch detection, MinRate OR semantics (threshold vs relative
  drop), paired bootstrap CI rendering, fail-fast validation, regression exit codes.
- 15 dedicated hardening tests on top of v0.4.0.

## v0.4.0 (2026-08-13)
- **Distributional behavioral regression**: `BehaviorMetric` protocol,
  `BehavioralContract`, `RegressionPolicy` (`MinRate`, `MaxValue`),
  `create_baseline` / `regress` API.
- Scoped invariants: `KeyPrecedenceInvariant`, `MaxConsecutiveInvariant`.
- 105 tests.

## v0.3.1 (2026-08-13)
- Public release.
- CLI help updated (includes `experiment` and `check`).
- README v0.3 section.

## v0.3.0 (2026-08-13)
- **Behavioral invariants**: `PrecedenceInvariant`, `ForbiddenInvariant`,
  `MaxCallsInvariant`, `PredicateInvariant` + `check_all`.
- `tt check RUN --invariants FILE` — turn recorded traces into regression tests.
- 97 tests, CI green.

## v0.2.1 (2026-08-13)
- **Workspace checkpoint**: `WorkspaceBackend` capture/restore (content-addressed,
  dedup'd via existing blob store).
- **Isolated stateful forks**: `tt fork` restores boundary state into a temp
  workspace (`cwd=temp`), never touches the user's repo.
- **`VerificationContext(run, workspace)`**: `CommandVerifier` runs in the fork's
  workspace.
- **`tt experiment`**: control ×n / treatment ×n fresh live rollouts from the same
  prefix state, with Δ_success, bootstrap 95% CI, trajectory distance (D_excess),
  and persistent artifacts.
- `TRACETAPE_REPLICA` seed propagation for stochastic agents.

## v0.2.0 (2026-08-13)
- **Correctness hardening**: fork prefix-completeness invariant, span-id/seq
  decoupling (no collisions), copy-on-match prefix (child = executed trace),
  single-source versioning (`_version.py` + pyproject dynamic).
- CI distribution gate (`python -m build` → fresh venv install → smoke).

## v0.2 (2026-08-13)
- **Forkable replay** (`HybridRuntime`): replay prefix → intervene → live suffix.
- Interventions: `ObservationReplace` (offline), `ModelSwap`.
- Run lineage DAG + `tt log --graph`.
- `tt diff --outcome` (structural vs outcome regression).
- Trajectory `distance()` (normalized LCS edit distance).
- Unified `rt.decision()` routing (tool + LLM adapters share the fork state machine).
- 84 tests.

## v0.1 (2026-08-12)
- **Record / replay / diff** for LLM agents.
- Zero-dependency core; `openai` optional extra (httpx transport adapter).
- `@vcr.tool` (sync + async), `vcr.openai(client)`.
- JSONL trace store + content-addressed blobs (>32KB).
- Secret redaction (applied before hashing/storing).
- Strict replay engine with beautiful mismatch diagnostics.
- LCS structural alignment + divergence taxonomy + first-divergence localization.
- CLI: `tt record / replay / inspect / diff / list`.
- 70 tests incl. `Replay(Record(P,x))==P(x)` property test.
- Benchmark: 100% replay fidelity, 100% first-divergence accuracy.
