//! Import weights from a SafeTensors `.safetensors` file and run inference.
//!
//! Usage:
//!     cargo run --bin import-safetensors -- [--weights weights/mnist.safetensors] [--image-index 42]

use burn::backend::NdArray;
use clap::Parser;

use burn_model_import_from_pytorch::importers::safetensors::load_from_safetensors;
use burn_model_import_from_pytorch::inference::infer;

type B = NdArray<f32>;

/// Import SafeTensors model weights and run MNIST inference
#[derive(Parser, Debug)]
#[command(name = "import-safetensors")]
#[command(about = "Load a SafeTensors weights file into a Burn model and run inference")]
struct Args {
    /// Path to the SafeTensors .safetensors weights file
    #[arg(short, long, default_value = "weights/mnist.safetensors")]
    weights: String,

    /// MNIST test image index to classify (0-9999)
    #[arg(short, long)]
    image_index: Option<usize>,
}

fn main() {
    env_logger::init();
    let args = Args::parse();

    println!("Loading SafeTensors weights from: {}", args.weights);

    let device = Default::default();
    let model: burn_model_import_from_pytorch::Model<B> =
        load_from_safetensors(&args.weights, &device)
            .expect("Failed to load SafeTensors model weights");

    infer(model, args.image_index);
}
