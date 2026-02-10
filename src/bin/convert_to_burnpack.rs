//! Convert PyTorch or SafeTensors weights to Burn's native Burnpack format.
//!
//! Usage:
//!     cargo run --bin convert-to-burnpack -- --format pytorch --output-dir ./weights
//!     cargo run --bin convert-to-burnpack -- --format safetensors --output-dir ./weights

use std::path::Path;

use burn::backend::NdArray;
use clap::Parser;

use burn_model_import_from_pytorch::importers::burnpack::save_to_burnpack;
use burn_model_import_from_pytorch::importers::pytorch::load_from_pytorch;
use burn_model_import_from_pytorch::importers::safetensors::load_from_safetensors;

type B = NdArray<f32>;

/// Convert model weights from PyTorch/SafeTensors to Burnpack format
#[derive(Parser, Debug)]
#[command(name = "convert-to-burnpack")]
#[command(about = "Convert PyTorch or SafeTensors weights to Burn's native Burnpack format")]
struct Args {
    /// Source weight format: "pytorch" or "safetensors"
    #[arg(short, long)]
    format: String,

    /// Path to the source weights file (auto-detected based on format if not specified)
    #[arg(long)]
    weights: Option<String>,

    /// Output directory for the .bpk file
    #[arg(short, long, default_value = ".")]
    output_dir: String,

    /// Output filename (without .bpk extension)
    #[arg(short, long, default_value = "mnist")]
    name: String,
}

fn main() {
    env_logger::init();
    let args = Args::parse();

    let device = Default::default();

    // Determine weights path
    let weights_path = args.weights.unwrap_or_else(|| match args.format.as_str() {
        "pytorch" => "weights/mnist.pt".to_string(),
        "safetensors" => "weights/mnist.safetensors".to_string(),
        _ => {
            eprintln!(
                "Error: Unsupported format '{}'. Use 'pytorch' or 'safetensors'.",
                args.format
            );
            std::process::exit(1);
        }
    });

    // Load model from source format
    let model: burn_model_import_from_pytorch::Model<B> = match args.format.as_str() {
        "pytorch" => {
            println!("Loading PyTorch weights from: {}", weights_path);
            load_from_pytorch(&weights_path, &device)
                .expect("Failed to load PyTorch weights")
        }
        "safetensors" => {
            println!("Loading SafeTensors weights from: {}", weights_path);
            load_from_safetensors(&weights_path, &device)
                .expect("Failed to load SafeTensors weights")
        }
        _ => {
            eprintln!(
                "Error: Unsupported format '{}'. Use 'pytorch' or 'safetensors'.",
                args.format
            );
            std::process::exit(1);
        }
    };

    // Save to Burnpack format
    let output_path = Path::new(&args.output_dir).join(&args.name);
    save_to_burnpack(&model, &output_path).expect("Failed to save model to Burnpack format");

    println!("Conversion complete: {}.bpk", output_path.display());
}
