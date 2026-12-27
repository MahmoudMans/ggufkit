# Architecture & Design Decisions (`DECISIONS.md`)

This log records autonomous engineering decisions made while implementing `ggufkit` against `SPEC.md`.

## ADR-001: Standardize on Rust Edition 2021
- **Status:** Accepted (Phase 0)
- **Context:** `cargo init` created `Cargo.toml` with `edition = "2024"`, while `SPEC.md` Section 2 specifies `edition = "2021"` (and the overview table notes `Edition 2021 / 2024`).
- **Decision:** Standardize on `edition = "2021"` to match the `SPEC.md` `Cargo.toml` blueprint cleanly and avoid edition-2024 lint or macro compatibility divergence across crates and environments.

## ADR-002: Offline Synthetic Test Fixtures
- **Status:** Accepted (Phase 0)
- **Context:** Automated tests must run in < 2 seconds completely offline without downloading external weights.
- **Decision:** Synthesize all test `.gguf` files deterministically in `tempfile::tempdir()`. Exclude `*.gguf` from version control via `.gitignore`.

## ADR-003: Commit `Cargo.lock` for Binary Reproducibility
- **Status:** Accepted (Phase 0)
- **Context:** `ggufkit` is primarily distributed and run as a binary CLI crate.
- **Decision:** Track `Cargo.lock` in git so offline builds, CI, and future hardening rounds resolve identical dependency versions.
