# Changelog

## Unreleased

- Added workspace settings for semantic recall vector write-back, concurrent MCP reads, experience access counting, and automatic graph links. Added `kairn learn --no-candidates` and a `verb` alias for `kn_judge`'s `relation`.
- Failed experience use-count updates are logged and no longer fail reads.
- Fix: a failed or interrupted write no longer leaves the shared connection inside a transaction (which pinned the WAL and blocked later writes). By default, requests on one server run one at a time (measured: kn_recall median 1.8 ms before, 1.7 ms after, 300 nodes).

## 0.3.2 - 2026-11-07

### Changed
- `kairn benchmark` runs in a temporary workspace and no longer needs a path. A path is still accepted but ignored, so a wrong path no longer exits 1. `--nodes` below 1 is refused. It used to leave edges and soft-deleted nodes in the workspace it was pointed at.

### Fixed
- README recall example shows real output and explains the `match_recency` kind and small-store scores.
- README warns that `kairn demo` adds sample data.
- README CLI section lists every command with its required arguments and flags.

### Added
- `RELEASING.md` with the quickstart check that runs before every tag.

### Security
- The `.mcpb` bundle lock (`packaging/mcpb/uv.lock`) takes the patched releases for 20 Dependabot alerts (2 critical): authlib 1.9.1, certifi 2026.10.18, dnspython 2.9.0, fastmcp and fastmcp-slim 3.4.10, joserfc 1.7.6, mcp 1.30.0, opentelemetry-api 1.45.1.
- The PyPI package `kairn-ai` does not pin these packages. A fresh `pip install kairn-ai` resolves their patched releases, but its ranges (for example `fastmcp>=2.14,<5.0`) still allow the vulnerable ones, so an existing environment keeps whatever it already has. Upgrade there with `pip install -U fastmcp mcp authlib`.

### All changes since 0.3.1
- be5be71 Bundle lock pins kairn-ai 0.3.1 now that it is on PyPI, merged after the 0.3.1 tag (#43)
- b460034 server.json sha256 for the 0.3.1 bundle (#44)
- 5f5e27b Plugin icon (#45)
- a5db2fa Plugin listing links (#46)
- 8f551a2 Plugin privacy page (#47)
- e04045e README matches real output; `kairn benchmark` in a temporary workspace (#56)
- a364323 Release checklist with the quickstart check (#57)
- Dependabot bundle lock updates #48, #49, #50, #51, #53, #54, #55

## 0.3.1 - 2026-10-11

### Changed
- `kairn serve` opens `~/.kairn` when no path is given, like `kairn init`. The plugin starts `kairn serve --init` without a path.
- `kairn serve` reads its log level from `KAIRN_LOG_LEVEL` or `log_level` in config.yaml (default `INFO`) before `--init`, and exits 1 with a one-line error on an unknown level or an unreadable config.yaml.

### Fixed
- A failed database open waits up to five seconds for aiosqlite's worker thread to stop before returning the error, avoiding "Event loop is closed" after the caller's loop closes. It logs a warning if the thread is still running. aiosqlite 0.21 or newer is required.
- `KAIRN_LOG_LEVEL` is read by `kairn serve` only, so `kairn init` no longer writes it into config.yaml.

### Added
- The Kairn plugin for Claude Code and Codex (`plugin/`, installable with `/plugin marketplace add primeline-ai/kairn`).

### All changes since 0.3.0
- 8134d23 Follow-ups after 0.3.0: log level, registry confirm step, test clock (#38)
- 3606a5a Add the Kairn plugin for Claude Code and Codex (#39)
- 46b8707 Wait for aiosqlite's worker thread on a failed database open (#40)
- 2658f32 Plugin launch test on Windows and per-tool Codex approval in the plugin README (#41)
- 77ed755 Plugin README desktop PATH guidance (#42)
- #43

## 0.3.0 - 2026-10-10

### Added
- `kairn serve --init` creates a missing workspace before starting the MCP server.

### All changes since 0.2.1
- 5891ff5 Add a 30 second panel video of how the repo works to the README header
- ae27170 fix: read the user config and packaging test inputs as UTF-8
- abcd4ea chore(deps): update fastmcp requirement from <4.0,>=2.14 to >=2.14,<5.0 (#32)
- 5bf95f8 chore(deps): bump pyjwt from 2.13.0 to 2.15.0 in /packaging/mcpb (#33)
- 3a51cf7 fix(tests): compare census paths with forward slashes on every OS
- 086b851 fix(tests): read and write source files as UTF-8 so the suite passes on Windows
- 80ece29 fix(recall): the model reported pure decay, and doctor answered with a traceback
- ec913d1 fix(config): say what the match floor measures, instead of calling it a percent
- a4669e3 fix(recall): one match scale across every surface that reports it
- eabdbb5 fix(recall): a question with nothing searchable in it is not a browse
- 2a52a6d docs(fts): name the caller that was actually exposed, measured not assumed
- 766a801 fix(fts): a query costs what its vocabulary costs, not the prompt's length
- 72074d3 fix(fts): a query costs what its vocabulary costs, not what the prompt's length costs
- 48a09c7 feat(recall): one compensatory score for experiences, instead of a decay bucket
- f3d2a51 docs: drop the Alpha label, and make the performance table reproducible (#31)
- 6ae4387 Rank context() nodes instead of returning an arbitrary handful (#30)
- 5f4008b Say what a relevance number means, and stop one source eating the whole result budget (#29)
- 06ba901 fix(recall): weight node relevance by query-term coverage, and make the tokenizer unicode-aware (#26)
- 3466c1c List Kairn in the official MCP registry (#28)
- 1de2bbe Ship an MCP Bundle so Kairn is installable outside pip (#27)
- 655b9b8 fix(recall): make experience relevance match-aware, and let it abstain
- 83dddee fix(recall): scale node relevance by query-term coverage
- f496be7 ci: run the suite on macOS and Windows, not only Linux (#24)
- 7212635 feat(recall): opt-in local-embedding semantic rerank (semantic_recall flag) (#23)
- e30f0a5 fix(recall): honest BM25 relevance for nodes + live min_relevance gate (#22)
- f2b8e6c fix(security): weakness-audit engine hardening - atomic route merge, git-import redaction, fail-closed JWT, uniform kn_* namespace (#21)
- b2095c2 docs(import): README 'Importing your history' - claude-code + privacy model (WOW-9 Phase 4) (#20)
- 72f5486 feat(import): kairn import claude-code - coarse transcript importer (WOW-9 Phase 3) (#19)
- 9e689b5 chore: stop tracking local .claude/plans working notes
- 4199297 feat(import): secret-redaction module for transcript import (WOW-9 Phase 2) (#18)
- a839bd4 fix: normalize bare-date --since to midnight (CI failure root cause)
- d7d25f5 chore: track item4/item5 UPF plan files (were untracked since creation)
- 098e4e6 docs(plan): mark WOW-9 Phase 1 gate PASS with EPT + RC-gate evidence
- 3e5f95c fix: address RC-gate findings in kairn import git
- 2f1fc8b docs: add benchmark scorecard visual + kairn import git section
- ac113d8 feat(import): add kairn import git - deterministic commit-metadata importer
