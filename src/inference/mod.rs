//! Inference module for running predictions with a loaded model.
//!
//! Provides functionality to run a single MNIST digit prediction using
//! a Burn model with loaded weights.

use burn::data::dataloader::Dataset;
use burn::data::dataset::vision::MnistDataset;
use burn::prelude::*;

use crate::model::Model;

/// Default test image index to use when none is specified.
const DEFAULT_IMAGE_INDEX: usize = 42;

/// Run inference on a single MNIST test image.
///
/// Loads an image from the MNIST test dataset, normalizes it using the same
/// constants as the PyTorch training pipeline (mean=0.1307, std=0.3081),
/// runs the forward pass, and prints the prediction.
///
/// # Arguments
///
/// * `model` - A `Model<B>` with loaded weights
/// * `image_index` - Optional index into the MNIST test set (0-9999). Uses 42 if None.
///
/// # Returns
///
/// The predicted digit label (0-9)
pub fn infer<B: Backend>(model: Model<B>, image_index: Option<usize>) -> u8 {
    let image_index = image_index.unwrap_or(DEFAULT_IMAGE_INDEX);

    assert!(
        image_index < 10000,
        "Image index must be less than 10000, got {}",
        image_index
    );

    let device = model.devices().into_iter().next().unwrap_or_default();

    log::info!("Loading MNIST test image at index {}", image_index);
    let dataset = MnistDataset::test();
    let item = dataset.get(image_index).unwrap();

    // Create a tensor from the image data
    let image_data: Vec<f32> = item.image.iter().copied().flatten().collect();
    let mut input =
        Tensor::<B, 1>::from_floats(image_data.as_slice(), &device).reshape([1, 1, 28, 28]);

    // Normalize using MNIST training constants (same as PyTorch pipeline)
    input = ((input / 255) - 0.1307) / 0.3081;

    log::info!("Running forward pass...");
    let output = model.forward(input);

    let predicted: u8 = output.argmax(1).into_scalar().elem();
    let actual = item.label;

    println!("Predicted: {}", predicted);
    println!("Actual:    {}", actual);

    if predicted == actual {
        println!("Result:    CORRECT");
    } else {
        println!("Result:    INCORRECT");
    }

    println!(
        "View image: https://huggingface.co/datasets/ylecun/mnist/viewer/mnist/test?row={}",
        image_index
    );

    predicted
}
