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

## ADR-004: Memory-Fit Units, Default Headroom, and Batch Size
- **Status:** Accepted (Milestone 2)
- **Context:** `SPEC.md` Section 4.2 specifies `--ram-gb`, `--bandwidth-gbs`, 75% macOS unified-memory safe ceiling, and a `batch_size` term in `scratch_bytes`.
- **Decision:** Treat `--ram-gb` and memory reporting in binary GiB (`1024^3` bytes) matching OS RAM reporting, treat `--bandwidth-gbs` against decimal model weight GB (`10^9` bytes) matching vendor memory bandwidth specs, default `headroom_pct` to `75.0%` on macOS and `80.0%` on Linux/other platforms, and use `batch_size = 1` for single-stream decode fit estimation.
