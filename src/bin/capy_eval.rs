use agent_capy::eval::{self, EvalArgs};
use agent_capy::exit;
use clap::Parser;
use std::path::PathBuf;
use std::process::ExitCode;

#[tokio::main]
async fn main() -> ExitCode {
    let args = EvalArgs::parse();
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    match eval::run_command(args, &cwd).await {
        Ok(code) => ExitCode::from(code),
        Err(err) => {
            let code = exit::exit_code_for_error(&err);
            eprintln!("Error: {err:#}");
            ExitCode::from(code)
        }
    }
}
