use lfm3_infer::cli::run_chat_cli;

// Binary entry point for the lfm3-infer streaming chat CLI.
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cli_args = args.get(1..).unwrap_or(&[]);
    if let Err(err) = run_chat_cli(cli_args) {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}
