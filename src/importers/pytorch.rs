//! PyTorch weight importer.
//!
//! Loads weights from a PyTorch `.pt` state dict file directly into a Burn model.

use burn::prelude::*;
use burn_store::{ModuleSnapshot, PytorchStore};

use crate::Model;

/// Load PyTorch weights from a `.pt` file into a Burn model.
///
/// # Arguments
///
/// * `weights_path` - Path to the `.pt` file containing the PyTorch state dict
/// * `device` - The backend device for tensor allocation
///
/// # Returns
///
/// A `Model<B>` with weights loaded from the PyTorch file
///
/// # Errors
///
/// Returns an error string if the weights file cannot be read or if the
/// weight names/shapes don't match the model architecture.
pub fn load_from_pytorch<B: Backend>(
    weights_path: &str,
    device: &B::Device,
) -> Result<Model<B>, String> {
    log::info!("Loading PyTorch model weights from: {}", weights_path);

    let mut model: Model<B> = Model::init(device);

    let mut store = PytorchStore::from_file(weights_path);
    model
        .load_from(&mut store)
        .map_err(|e| format!("Failed to load PyTorch weights from '{}': {}", weights_path, e))?;

    log::info!("Successfully loaded PyTorch weights");
    Ok(model)
}
