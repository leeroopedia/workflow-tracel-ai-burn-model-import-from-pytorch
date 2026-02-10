//! Burn Model Import from PyTorch
//!
//! This library provides functionality to import pre-trained PyTorch model weights
//! into a Burn model, optionally convert to Burnpack format, and run inference.

pub mod importers;
pub mod inference;
pub mod model;

pub use inference::infer;
pub use model::Model;
