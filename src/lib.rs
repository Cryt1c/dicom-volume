//! # DICOM-volume library
//!
//! This crate serves a high-level API for handling multiple DICOM files as
//! volumes

//!
//! This library is part of the dicom-rs ecosystem and leverages its component
//! to provide a volume representation of multiple DICOM files.
//! Volumes can either be loaded from multiple [`FileDicomObject<InMemDicomObject>`] or from a
//! specified folder where each ".dcm" file is read from.
//! If the environment supports it the DICOM files are loaded in parallel
//! using rayon. The volume can be sliced in the three different medical axes:
//!  - Axial
//!  - Coronal
//!  - Sagittal
//!
//!  Library consumers can chose whether the Coronal and Sagittal slices
//!  should be interpolated to preserve the aspect ratios between of the
//!  images. DICOM files are assumed to have the following attributes:
//!   - Axial data set (Only Coronal and Sagittal axes are interpolated)
//!   - No multiframe (always the first frame is used)
//!   - Images from the same series (Series Instance UID) and acquisition
//!     (Acquisition Number)
//!
//!   Slice extraction comes in two flavors:
//!   - [`Volume::get_image_from_axis`] renders grayscale u8 images with a
//!     DICOM linear VOI window fused into the SIMD/GPU pipeline. The window
//!     is given in rescaled units (HU for CT); when none is passed, the
//!     series' `WindowCenter`/`WindowWidth` is applied automatically (the
//!     +32768 offset of signed CT volumes is handled internally).
//!   - [`Volume::get_u16_slice_from_axis`] returns the raw 16-bit values
//!     without any windowing or normalization, for ML pipelines or
//!     consumers that window the data interactively.
//!
//!   Contributions are highly welcome!
//!
//! # Roadmap
//!
//!  - Trilinear interpolation
//!  - Cubic interpolation
//!  - Caching of images
//!
//! # Examples
//!
//! ## Reading multiple DICOM files into a volume
//!
//! To read all DICOM files from the dicom/ directory, sort them by
//! InstanceNumber. Then get the image at the center of the volume in the
//! Sagittal axis.
//!
//! ```no_run
//! # use dicom_volume::{volume_loader::VolumeLoader, enums::{Orientation, Interpolation, SortBy}};
//! # use std::path::PathBuf;
//! # tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap().block_on(async {
//! let volume = VolumeLoader::load_from_directory(&PathBuf::from("dicom"), SortBy::InstanceNumber)
//!     .expect("should have loaded files from directory");
//! let image = volume
//!     .get_image_from_axis(
//!         volume.dim().2 / 2,
//!         Orientation::Sagittal,
//!         Interpolation::Linear,
//!         // None -> the series' WindowCenter/WindowWidth, or full range
//!         None,
//!         None,
//!     )
//!     .await
//!     .expect("should have returned image at center of volume");
//! image.save("result.png");
//! # })
//! ```
//!
//! [`FileDicomObject<InMemDicomObject>`]: https://docs.rs/dicom-object/latest/dicom_object/struct.FileDicomObject.html

pub mod enums;
pub mod gpu_interpolator;
mod interpolator;
mod simd;
pub mod volume;
pub mod volume_loader;
