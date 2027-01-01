mod config;
mod daemon;
mod filters;
mod gestures;
mod preview;
mod snap;
mod uinput;
mod vision;

use clap::{Parser, Subcommand};
use std::path::PathBuf;
use std::process::ExitCode;

use config::{load_config, CameraSource};

const UDEV_INSTRUCTIONS: &str = r#"Per permettere al servizio utente di creare un mouse virtuale via /dev/uinput senza root:

1. Crea la regola udev:
   echo 'KERNEL=="uinput", GROUP="input", MODE="0660", OPTIONS+="static_node=uinput"' | sudo tee /etc/udev/rules.d/99-uinput.rules

2. Aggiungi il tuo utente al gruppo 'input':
   sudo usermod -aG input "$USER"

3. Ricarica le regole udev (poi fai logout/login se hai appena aggiunto il gruppo):
   sudo udevadm control --reload-rules && sudo udevadm trigger /dev/uinput
"#;

#[derive(Parser)]
#[command(name = "handgestures", about = "Wayland webcam hand gesture mouse control")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    Run {
        #[arg(long)]
        preview: bool,
        #[arg(long)]
        no_preview: bool,
        #[arg(long)]
        camera: Option<String>,
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long)]
        start_paused: bool,
    },
    Toggle,
    Pause,
    Resume,
    Status,
    Stop,
    SetupUdev,
}

fn main() -> ExitCode {
    let cli = Cli::parse();

    match cli.command {
        Commands::SetupUdev => {
            println!("{UDEV_INSTRUCTIONS}");
            ExitCode::SUCCESS
        }
        Commands::Run {
            preview,
            no_preview,
            camera,
            config,
            start_paused,
        } => {
            let mut cfg = load_config(config.as_deref());
            if let Some(cam) = camera {
                cfg.camera.index = if cam.eq_ignore_ascii_case("auto") {
                    CameraSource::Auto("auto".to_string())
                } else {
                    match cam.parse::<u32>() {
                        Ok(idx) => CameraSource::Index(idx),
                        Err(_) => CameraSource::Auto(cam),
                    }
                };
            }
            if start_paused {
                cfg.start_paused = true;
            }
            let show_preview = if no_preview {
                false
            } else if preview {
                true
            } else {
                cfg.preview.enabled
            };
            if let Err(err) = daemon::run_daemon(cfg, show_preview) {
                eprintln!("Error: {err}");
                return ExitCode::FAILURE;
            }
            ExitCode::SUCCESS
        }
        Commands::Toggle => send("toggle"),
        Commands::Pause => send("pause"),
        Commands::Resume => send("resume"),
        Commands::Status => send("status"),
        Commands::Stop => send("stop"),
    }
}

fn send(cmd: &str) -> ExitCode {
    match daemon::send_ipc_command(cmd, None) {
        Ok(resp) => {
            print!("{resp}");
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("{err}");
            ExitCode::FAILURE
        }
    }
}
