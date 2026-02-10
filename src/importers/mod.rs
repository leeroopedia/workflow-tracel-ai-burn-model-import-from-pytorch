//! Weight importers for different serialization formats.
//!
//! This module provides functions to load pre-trained weights into a Burn model
//! from various formats:
//!
//! - **PyTorch** (.pt): Direct loading from PyTorch state dict files
//! - **SafeTensors** (.safetensors): Loading with PyTorch-to-Burn naming adapter
//! - **Burnpack** (.bpk): Loading from Burn's native optimized format

pub mod burnpack;
pub mod pytorch;
pub mod safetensors;
