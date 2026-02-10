//! Burnpack weight importer and converter.
//!
//! Loads weights from Burn's native `.bpk` format and provides conversion
//! from other formats to Burnpack.

use std::path::Path;

use burn::prelude::*;
use burn_store::{BurnpackStore, ModuleSnapshot};

use crate::Model;

/// Load weights from a Burnpack `.bpk` file into a Burn model.
///
/// Burnpack is Burn's native serialization format, optimized for fast loading
/// without any adapter or format translation overhead.
///
/// # Arguments
///
/// * `model_path` - Path to the `.bpk` file (without the .bpk extension)
/// * `device` - The backend device for tensor allocation
///
/// # Returns
///
/// A `Model<B>` with weights loaded from the Burnpack file
///
/// # Errors
///
/// Returns an error string if the file cannot be read or if the model
/// architecture doesn't match the stored weights.
pub fn load_from_burnpack<B: Backend>(
    model_path: &str,
    device: &B::Device,
) -> Result<Model<B>, String> {
    log::info!("Loading Burnpack model weights from: {}.bpk", model_path);

    let mut model: Model<B> = Model::init(device);

    let mut store = BurnpackStore::from_file(model_path);
    model
        .load_from(&mut store)
        .map_err(|e| format!("Failed to load Burnpack model from '{}.bpk': {}", model_path, e))?;

    log::info!("Successfully loaded Burnpack weights");
    Ok(model)
}

/// Save a loaded Burn model to Burnpack format.
///
/// # Arguments
///
/// * `model` - The model with loaded weights to save
/// * `output_path` - Directory and filename base for the output `.bpk` file
///
/// # Errors
///
/// Returns an error string if the file cannot be written.
pub fn save_to_burnpack<B: Backend>(
    model: &Model<B>,
    output_path: &Path,
) -> Result<(), String> {
    log::info!("Saving model to Burnpack format: {}.bpk", output_path.display());

    let mut store = BurnpackStore::from_file(output_path).overwrite(true);
    model
        .save_into(&mut store)
        .map_err(|e| format!("Failed to save model to '{}.bpk': {}", output_path.display(), e))?;

    log::info!("Successfully saved model to {}.bpk", output_path.display());
    Ok(())
}
