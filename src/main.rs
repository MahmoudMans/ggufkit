use std::io::{self, Write};
use std::process::ExitCode;

use clap::Parser;
use ggufkit::cli::{self, BenchOptions, Cli, Commands, RunOptions};
use ggufkit::fit::{self, FitOptions};
use ggufkit::gguf::GgufFile;
use ggufkit::tui;
use ggufkit::verify;
use ggufkit::{GgufError, Result};

#[cfg(unix)]
mod sigint {
    use std::ffi::c_int;
    use std::sync::atomic::{AtomicBool, Ordering};

    const SIGINT: c_int = 2;
    type SigHandler = *const ();

    extern "C" {
        fn signal(sig: c_int, handler: SigHandler) -> SigHandler;
    }

    static INTERRUPTED: AtomicBool = AtomicBool::new(false);

    extern "C" fn handle_sigint(_sig: c_int) {
        INTERRUPTED.store(true, Ordering::Relaxed);
    }

    pub struct SigintGuard {
        prev: SigHandler,
    }

    impl SigintGuard {
        pub fn install() -> Self {
            INTERRUPTED.store(false, Ordering::Relaxed);
            // SAFETY: `handle_sigint` only performs a lock-free atomic store, which is
            // async-signal-safe. The previous disposition is restored on Drop.
            let prev = unsafe { signal(SIGINT, handle_sigint as *const ()) };
            Self { prev }
        }

        pub fn flag() -> &'static AtomicBool {
            &INTERRUPTED
        }
    }

    impl Drop for SigintGuard {
        fn drop(&mut self) {
            let sig_err = std::ptr::without_provenance::<()>(usize::MAX);
            if self.prev != sig_err {
                // SAFETY: Restores the valid prior signal disposition returned by `signal`.
                unsafe {
                    let _ = signal(SIGINT, self.prev);
                }
            }
        }
    }
}

#[cfg(not(unix))]
mod sigint {
    use std::sync::atomic::AtomicBool;

    static INTERRUPTED: AtomicBool = AtomicBool::new(false);

    pub struct SigintGuard;

    impl SigintGuard {
        pub fn install() -> Self {
            Self
        }

        pub fn flag() -> &'static AtomicBool {
            &INTERRUPTED
        }
    }
}

fn run(cli: Cli) -> Result<bool> {
    match cli.command {
        Commands::Fit {
            model,
            ram_gb,
            headroom_pct,
            bandwidth_gbs,
            json,
        } => {
            let gguf = GgufFile::open(&model)?;
            let options = FitOptions {
                ram_gb,
                headroom_pct,
                bandwidth_gbs,
                batch_size: 1,
            };
            let report = fit::calculate_fit(&gguf, &options)?;
            let mut stdout = io::stdout().lock();
            if json {
                let encoded = serde_json::to_string_pretty(&report).map_err(|err| {
                    GgufError::InvalidArgument(format!("JSON serialization failed: {err}"))
                })?;
                writeln!(stdout, "{encoded}")?;
            } else {
                write!(stdout, "{report}")?;
            }
            stdout.flush()?;
            Ok(true)
        }
        Commands::Inspect { model } => {
            tui::run_tui(&model)?;
            Ok(true)
        }
        Commands::Verify {
            model,
            sha256,
            json,
        } => {
            let report = verify::verify_gguf(&model, sha256)?;
            let mut stdout = io::stdout().lock();
            if json {
                let encoded = serde_json::to_string_pretty(&report).map_err(|err| {
                    GgufError::InvalidArgument(format!("JSON serialization failed: {err}"))
                })?;
                writeln!(stdout, "{encoded}")?;
            } else {
                write!(stdout, "{report}")?;
            }
            stdout.flush()?;
            Ok(report.ok)
        }
        Commands::Run {
            model,
            prompt,
            max_tokens,
            ctx_size,
            temp,
            top_k,
            top_p,
            repeat_penalty,
            repeat_last_n,
            seed,
            threads,
        } => {
            let gguf = GgufFile::open(&model)?;
            let options = RunOptions {
                prompt,
                max_tokens,
                ctx_size,
                temp,
                top_k,
                top_p,
                repeat_penalty,
                repeat_last_n,
                seed,
                threads,
            };
            let _sigint_guard = sigint::SigintGuard::install();
            let mut stdout = io::stdout().lock();
            let mut stderr = io::stderr().lock();
            let _stats = cli::execute_run(
                &gguf,
                &options,
                sigint::SigintGuard::flag(),
                &mut stdout,
                &mut stderr,
            )?;
            Ok(true)
        }
        Commands::Tokenize {
            model,
            text,
            no_bos,
        } => {
            let gguf = GgufFile::open(&model)?;
            let mut stdout = io::stdout().lock();
            let _ids = cli::execute_tokenize(&gguf, &text, no_bos, &mut stdout)?;
            Ok(true)
        }
        Commands::Bench {
            model,
            tokens,
            threads,
        } => {
            let resolved_threads = threads.unwrap_or_else(|| {
                vec![std::thread::available_parallelism()
                    .map_or(1, usize::from)
                    .clamp(1, ggufkit::ops::MAX_THREADS)]
            });
            let gguf = GgufFile::open(&model)?;
            let options = BenchOptions {
                tokens,
                threads: resolved_threads,
            };
            let mut stdout = io::stdout().lock();
            let _report = cli::execute_bench(&gguf, &options, &mut stdout)?;
            Ok(true)
        }
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(err) => {
            let _ = writeln!(io::stderr(), "error: {err}");
            ExitCode::FAILURE
        }
    }
}
