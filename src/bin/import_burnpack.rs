//! Import weights from a Burnpack `.bpk` file and run inference.
//!
//! Usage:
//!     cargo run --bin import-burnpack -- --model weights/mnist [--image-index 42]

use burn::backend::NdArray;
use clap::Parser;

use burn_model_import_from_pytorch::importers::burnpack::load_from_burnpack;
use burn_model_import_from_pytorch::inference::infer;

type B = NdArray<f32>;

/// Load a Burnpack model and run MNIST inference
#[derive(Parser, Debug)]
#[command(name = "import-burnpack")]
#[command(about = "Load a Burnpack .bpk weights file and run inference")]
struct Args {
    /// Path to the Burnpack model file (without .bpk extension)
    #[arg(short, long)]
    model: String,

    /// MNIST test image index to classify (0-9999)
    #[arg(short, long)]
    image_index: Option<usize>,
}

fn main() {
    env_logger::init();
    let args = Args::parse();

    println!("Loading Burnpack model from: {}.bpk", args.model);

    let device = Default::default();
    let model: burn_model_import_from_pytorch::Model<B> =
        load_from_burnpack(&args.model, &device)
            .expect("Failed to load Burnpack model");

    infer(model, args.image_index);
}
