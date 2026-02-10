//! SafeTensors weight importer.
//!
//! Loads weights from a `.safetensors` file into a Burn model, using the
//! `PyTorchToBurnAdapter` to translate parameter naming conventions between
//! the two frameworks.

use burn::prelude::*;
use burn_store::{ModuleSnapshot, PyTorchToBurnAdapter, SafetensorsStore};

use crate::Model;

/// Load SafeTensors weights from a `.safetensors` file into a Burn model.
///
/// Uses the `PyTorchToBurnAdapter` to handle differences in parameter naming
/// between PyTorch and Burn (e.g., batch norm running_mean, weight/bias naming).
///
/// # Arguments
///
/// * `weights_path` - Path to the `.safetensors` file
/// * `device` - The backend device for tensor allocation
///
/// # Returns
///
/// A `Model<B>` with weights loaded from the SafeTensors file
///
/// # Errors
///
/// Returns an error string if the weights file cannot be read or if the
/// weight names/shapes don't match the model architecture after adaptation.
pub fn load_from_safetensors<B: Backend>(
    weights_path: &str,
    device: &B::Device,
) -> Result<Model<B>, String> {
    log::info!("Loading SafeTensors model weights from: {}", weights_path);

    let mut model: Model<B> = Model::init(device);

    let mut store = SafetensorsStore::from_file(weights_path)
        .with_from_adapter(PyTorchToBurnAdapter);
    model
        .load_from(&mut store)
        .map_err(|e| format!("Failed to load SafeTensors weights from '{}': {}", weights_path, e))?;

    log::info!("Successfully loaded SafeTensors weights");
    Ok(model)
}
