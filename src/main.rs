use std::process::ExitCode;

use clap::Parser;
use ggufkit::cli::{Cli, Commands};
use ggufkit::fit::{self, FitOptions};
use ggufkit::gguf::GgufFile;
use ggufkit::tui;
use ggufkit::verify;
use ggufkit::{GgufError, Result};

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
            if json {
                let encoded = serde_json::to_string_pretty(&report).map_err(|err| {
                    GgufError::InvalidArgument(format!("JSON serialization failed: {err}"))
                })?;
                println!("{encoded}");
            } else {
                print!("{report}");
            }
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
            if json {
                let encoded = serde_json::to_string_pretty(&report).map_err(|err| {
                    GgufError::InvalidArgument(format!("JSON serialization failed: {err}"))
                })?;
                println!("{encoded}");
            } else {
                print!("{report}");
            }
            Ok(report.ok)
        }
        Commands::Run { .. } => Err(GgufError::NotYetImplemented("run (Milestone 6)")),
        Commands::Tokenize { .. } => Err(GgufError::NotYetImplemented("tokenize (Milestone 6)")),
        Commands::Bench { .. } => Err(GgufError::NotYetImplemented("bench (Milestone 7)")),
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
