use std::path::PathBuf;

use dicom_volume::{
    enums::{Interpolation, Orientation, SortBy},
    gpu_interpolator::GpuInterpolator,
    volume_loader::VolumeLoader,
};

/// Renders the middle Coronal and Sagittal slices of the volume in `dicom/`
/// to `coronal.png` and `sagittal.png`, once via the GPU interpolator and
/// once via the CPU (rayon) path, prefixed `gpu_` / `cpu_`.
#[tokio::main(flavor = "current_thread")]
async fn main() {
    let volume = VolumeLoader::load_from_directory(PathBuf::from("dicom"), SortBy::InstanceNumber)
        .expect("load");
    let gpu = GpuInterpolator::try_new(&volume.data)
        .await
        .expect("no GPU adapter supporting 16-bit float textures");

    // Volume dimensions are (z, y, x). Coronal slices are indexed along y,
    // sagittal slices along x.
    let (_, y, x) = volume.dim();
    let slices = [
        ("coronal", Orientation::Coronal, y / 2),
        ("sagittal", Orientation::Sagittal, x / 2),
    ];

    for (name, orientation, index) in slices {
        for (prefix, gpu) in [("gpu", Some(&gpu)), ("cpu", None)] {
            let filename = format!("{prefix}_{name}.png");
            let image = volume
                .get_image_from_axis(index, orientation, Interpolation::Linear, None, gpu)
                .await
                .unwrap_or_else(|| panic!("no {name} slice at index {index}"));
            image.save(&filename).expect("save png");
            println!(
                "wrote {filename} (middle {name} slice, index {index}, {}x{})",
                image.width(),
                image.height()
            );
        }
    }
}
