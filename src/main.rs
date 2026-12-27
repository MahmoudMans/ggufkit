use std::process::ExitCode;

use clap::Parser;
use ggufkit::cli::{Cli, Commands};
use ggufkit::{GgufError, Result};

fn run(cli: Cli) -> Result<()> {
    match cli.command {
        Commands::Fit { .. } => Err(GgufError::NotYetImplemented("fit (Milestone 2)")),
        Commands::Inspect { .. } => Err(GgufError::NotYetImplemented("inspect (Milestone 3)")),
        Commands::Verify { .. } => Err(GgufError::NotYetImplemented("verify (Milestone 2)")),
        Commands::Run { .. } => Err(GgufError::NotYetImplemented("run (Milestone 6)")),
        Commands::Tokenize { .. } => Err(GgufError::NotYetImplemented("tokenize (Milestone 6)")),
        Commands::Bench { .. } => Err(GgufError::NotYetImplemented("bench (Milestone 7)")),
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
