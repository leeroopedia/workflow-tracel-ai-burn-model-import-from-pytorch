//! Import weights from a PyTorch `.pt` file and run inference.
//!
//! Usage:
//!     cargo run --bin import-pytorch -- [--weights weights/mnist.pt] [--image-index 42]

use burn::backend::NdArray;
use clap::Parser;

use burn_model_import_from_pytorch::importers::pytorch::load_from_pytorch;
use burn_model_import_from_pytorch::inference::infer;

type B = NdArray<f32>;

/// Import PyTorch model weights and run MNIST inference
#[derive(Parser, Debug)]
#[command(name = "import-pytorch")]
#[command(about = "Load a PyTorch .pt weights file into a Burn model and run inference")]
struct Args {
    /// Path to the PyTorch .pt weights file
    #[arg(short, long, default_value = "weights/mnist.pt")]
    weights: String,

    /// MNIST test image index to classify (0-9999)
    #[arg(short, long)]
    image_index: Option<usize>,
}

fn main() {
    env_logger::init();
    let args = Args::parse();

    println!("Loading PyTorch weights from: {}", args.weights);

    let device = Default::default();
    let model: burn_model_import_from_pytorch::Model<B> =
        load_from_pytorch(&args.weights, &device)
            .expect("Failed to load PyTorch model weights");

    infer(model, args.image_index);
}
