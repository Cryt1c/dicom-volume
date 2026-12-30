use crate::{enums::SortBy, volume::Volume};

use dicom::{
    object::{FileDicomObject, InMemDicomObject, open_file},
    pixeldata::{ConvertOptions, PixelDecoder, VoiLutOption},
};
use dicom_dictionary_std::tags;
use ndarray::{Array2, Array3, s};
use rayon::prelude::*;
use std::{fs, path::Path};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum VolumeLoaderError {
    #[error("No valid DICOM images found")]
    NoValidImages,

    #[error("Inconsistent image dimensions")]
    InconsistentDimensions,

    #[error("Missing spacing information")]
    MissingSpacing,

    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    #[error("DICOM error: {0}")]
    Dicom(#[from] dicom::object::ReadError),
}

pub struct VolumeLoader;

impl VolumeLoader {
    /// Load a volume from DICOM objects
    ///
    /// # Arguments
    ///
    /// * `dicom_objects` - Slice of DICOM file objects
    /// * `sort_by` - Method to sort the slices
    ///
    /// # Errors
    ///
    /// Returns error if no valid images found or dimensions are inconsistent
    pub fn load_from_dicom_objects(
        dicom_objects: &[FileDicomObject<InMemDicomObject>],
        sort_by: SortBy,
    ) -> Result<Volume, VolumeLoaderError> {
        let mut images_with_order: Vec<_> = dicom_objects
            .par_iter()
            .filter_map(|dicom_object| Self::extract_image_with_order(dicom_object, &sort_by))
            .collect();

        let skipped = dicom_objects.len() - images_with_order.len();
        if skipped > 0 {
            eprintln!(
                "skipped {skipped} of {} DICOM objects (missing pixel data, unsupported encoding, or missing sort tag)",
                dicom_objects.len()
            );
        }

        if images_with_order.is_empty() {
            return Err(VolumeLoaderError::NoValidImages);
        }

        Self::sort_images(&mut images_with_order, sort_by);

        let images: Vec<_> = images_with_order
            .into_iter()
            .map(|(_, image)| image)
            .collect();

        Self::validate_dimensions(&images)?;

        let volume_array = Self::build_volume_array(&images);
        let spacing = Self::get_spacing(dicom_objects).ok_or(VolumeLoaderError::MissingSpacing)?;
        let signed = Self::is_signed(dicom_objects);

        let mut volume = Volume::new(volume_array, spacing);
        volume.signed = signed;
        volume.default_window = Self::get_default_window(dicom_objects);
        Ok(volume)
    }

    /// Whether the samples of this series are stored signed
    /// (`PixelRepresentation` = 1).
    fn is_signed(dicom_objects: &[FileDicomObject<InMemDicomObject>]) -> bool {
        dicom_objects.iter().any(|dicom_object| {
            dicom_object
                .element(tags::PIXEL_REPRESENTATION)
                .ok()
                .and_then(|element| element.to_int::<u16>().ok())
                .is_some_and(|representation| representation == 1)
        })
    }

    /// The default VOI window `(center, width)` the series declares, from
    /// the first object carrying both `WindowCenter` and `WindowWidth`.
    ///
    /// The values are in rescaled units (HU for CT), matching the volume
    /// data. Both attributes may hold multiple windows; the first is used.
    fn get_default_window(
        dicom_objects: &[FileDicomObject<InMemDicomObject>],
    ) -> Option<(f32, f32)> {
        dicom_objects.iter().find_map(|dicom_object| {
            let center = dicom_object
                .element(tags::WINDOW_CENTER)
                .ok()?
                .to_multi_float32()
                .ok()?;
            let width = dicom_object
                .element(tags::WINDOW_WIDTH)
                .ok()?
                .to_multi_float32()
                .ok()?;
            Some((*center.first()?, *width.first()?))
        })
    }

    /// Load a volume from file paths
    pub fn load_from_file_paths(
        paths: &[impl AsRef<Path> + Sync],
        sort_by: SortBy,
    ) -> Result<Volume, VolumeLoaderError> {
        let objects: Result<Vec<_>, _> = paths
            .par_iter()
            .map(|path| open_file(path.as_ref()))
            .collect();

        Self::load_from_dicom_objects(&objects?, sort_by)
    }

    /// Load a volume from a directory containing .dcm files
    pub fn load_from_directory(
        path: impl AsRef<Path>,
        sort_by: SortBy,
    ) -> Result<Volume, VolumeLoaderError> {
        let paths: Vec<_> = fs::read_dir(path.as_ref())?
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| {
                path.extension()
                    .and_then(|s| s.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("dcm"))
            })
            .collect();

        if paths.is_empty() {
            return Err(VolumeLoaderError::NoValidImages);
        }

        Self::load_from_file_paths(&paths, sort_by)
    }

    fn extract_image_with_order(
        dicom_object: &FileDicomObject<InMemDicomObject>,
        sort_by: &SortBy,
    ) -> Option<(Option<f32>, Array2<u16>)> {
        let order = Self::get_sort_order(dicom_object, sort_by)?;
        let image_2d = Self::decode_image(dicom_object)?;
        Some((order, image_2d))
    }

    fn get_sort_order(
        dicom_object: &FileDicomObject<InMemDicomObject>,
        sort_by: &SortBy,
    ) -> Option<Option<f32>> {
        match sort_by {
            SortBy::ImagePositionPatient => {
                let pos = dicom_object
                    .element(tags::IMAGE_POSITION_PATIENT)
                    .ok()?
                    .to_multi_float32()
                    .ok()?;
                Some(pos.get(2).copied())
            }
            SortBy::TablePosition => {
                let pos = dicom_object
                    .element(tags::TABLE_POSITION)
                    .ok()?
                    .to_float32()
                    .ok();
                Some(pos)
            }
            SortBy::InstanceNumber => {
                let num = dicom_object
                    .element(tags::INSTANCE_NUMBER)
                    .ok()?
                    .to_int::<i32>()
                    .ok()
                    .map(|n| n as f32);
                Some(num)
            }
            SortBy::None => Some(Some(0.0)),
        }
    }

    fn decode_image(
        dicom_object: &FileDicomObject<InMemDicomObject>,
    ) -> Option<ndarray::ArrayBase<ndarray::OwnedRepr<u16>, ndarray::Dim<[usize; 2]>>> {
        let pixel_data = dicom_object.decode_pixel_data().ok()?;
        // `Identity` keeps the stored values (after modality rescale) in the
        // volume instead of applying the file's window level or a per-file
        // min-max stretch. Windowing is Cornerstone3D's job, and per-file
        // normalization would make slices mutually inconsistent, which
        // shows up as artifacts in resampled MPR planes.
        let options = ConvertOptions::new().with_voi_lut(VoiLutOption::Identity);

        let signed = dicom_object
            .element(tags::PIXEL_REPRESENTATION)
            .ok()
            .and_then(|element| element.to_int::<u16>().ok())
            .is_some_and(|representation| representation == 1);

        if signed {
            // Signed samples (CT Hounsfield units) can be negative, so they
            // cannot be cast to the volume's u16 element type directly (the
            // conversion fails and the slice would be dropped). Decode as
            // i32 and shift by +32768 into u16 space instead: a linear,
            // reversible mapping applied identically to every slice, so
            // MPR resampling stays consistent. True HU values are the
            // volume values minus 32768.
            Some(
                pixel_data
                    .to_ndarray_with_options::<i32>(&options)
                    .ok()?
                    .slice_move(s![0, .., .., 0])
                    .mapv(|value: i32| (value.clamp(-32768, 32767) + 32768) as u16),
            )
        } else {
            Some(
                pixel_data
                    .to_ndarray_with_options::<u16>(&options)
                    .ok()?
                    .slice_move(s![0, .., .., 0]),
            )
        }
    }

    fn sort_images(images_with_order: &mut [(Option<f32>, Array2<u16>)], sort_by: SortBy) {
        if !matches!(sort_by, SortBy::None) {
            images_with_order
                .sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        }

        if matches!(sort_by, SortBy::ImagePositionPatient) {
            images_with_order.reverse();
        }
    }

    fn validate_dimensions(
        images: &[ndarray::ArrayBase<ndarray::OwnedRepr<u16>, ndarray::Dim<[usize; 2]>>],
    ) -> Result<(), VolumeLoaderError> {
        let first_dim = images[0].dim();
        if images.iter().any(|img| img.dim() != first_dim) {
            return Err(VolumeLoaderError::InconsistentDimensions);
        }
        Ok(())
    }

    fn build_volume_array(
        images: &[ndarray::ArrayBase<ndarray::OwnedRepr<u16>, ndarray::Dim<[usize; 2]>>],
    ) -> Array3<u16> {
        let (height, width) = images[0].dim();
        let depth = images.len();
        let mut volume = Array3::<u16>::zeros((depth, height, width));

        for (i, image) in images.iter().enumerate() {
            volume.slice_mut(s![i, .., ..]).assign(image);
        }

        volume
    }

    fn get_spacing(dicom_objects: &[FileDicomObject<InMemDicomObject>]) -> Option<(f32, f32, f32)> {
        dicom_objects.iter().find_map(|dicom_object| {
            let pixel_spacing = dicom_object
                .element(tags::PIXEL_SPACING)
                .ok()?
                .to_multi_float32()
                .ok()?;

            let slice_thickness = dicom_object
                .element(tags::SLICE_THICKNESS)
                .ok()?
                .to_float32()
                .ok()?;

            Some((pixel_spacing[0], pixel_spacing[1], slice_thickness))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use dicom::core::{DataElement, VR, value::PrimitiveValue};
    use dicom::object::FileMetaTableBuilder;

    /// Build a synthetic single-frame, single-channel, 16-bit grayscale
    /// DICOM object holding `samples` in a 1 x N image.
    ///
    /// `rescale` is `(slope, intercept)` for the modality LUT,
    /// `window` is `(WindowCenter, WindowWidth)` as DS value lists (pass
    /// multiple windows as several entries, e.g. `&["40", "100"]`).
    fn synthetic_object(
        pixel_representation: u16,
        samples: &[i16],
        rescale: Option<(f32, f32)>,
        window: Option<(&[&str], &[&str])>,
        with_spacing: bool,
    ) -> FileDicomObject<InMemDicomObject> {
        let mut elements = vec![
            DataElement::new(tags::ROWS, VR::US, PrimitiveValue::from(1_u16)),
            DataElement::new(
                tags::COLUMNS,
                VR::US,
                PrimitiveValue::from(samples.len() as u16),
            ),
            DataElement::new(tags::SAMPLES_PER_PIXEL, VR::US, PrimitiveValue::from(1_u16)),
            DataElement::new(tags::BITS_ALLOCATED, VR::US, PrimitiveValue::from(16_u16)),
            DataElement::new(tags::BITS_STORED, VR::US, PrimitiveValue::from(16_u16)),
            DataElement::new(tags::HIGH_BIT, VR::US, PrimitiveValue::from(15_u16)),
            DataElement::new(tags::PHOTOMETRIC_INTERPRETATION, VR::CS, "MONOCHROME2"),
            DataElement::new(
                tags::PIXEL_REPRESENTATION,
                VR::US,
                PrimitiveValue::from(pixel_representation),
            ),
            DataElement::new(
                tags::PIXEL_DATA,
                VR::OW,
                PrimitiveValue::U16(samples.iter().map(|&s| s as u16).collect()),
            ),
        ];

        if let Some((slope, intercept)) = rescale {
            elements.push(DataElement::new(
                tags::RESCALE_SLOPE,
                VR::DS,
                slope.to_string(),
            ));
            elements.push(DataElement::new(
                tags::RESCALE_INTERCEPT,
                VR::DS,
                intercept.to_string(),
            ));
        }

        if let Some((center, width)) = window {
            elements.push(DataElement::new(
                tags::WINDOW_CENTER,
                VR::DS,
                PrimitiveValue::Strs(center.iter().map(|s| s.to_string()).collect()),
            ));
            elements.push(DataElement::new(
                tags::WINDOW_WIDTH,
                VR::DS,
                PrimitiveValue::Strs(width.iter().map(|s| s.to_string()).collect()),
            ));
        }

        if with_spacing {
            elements.push(DataElement::new(
                tags::PIXEL_SPACING,
                VR::DS,
                PrimitiveValue::Strs(["0.5".to_string(), "0.5".to_string()].into_iter().collect()),
            ));
            elements.push(DataElement::new(tags::SLICE_THICKNESS, VR::DS, "1.0"));
        }

        let meta = FileMetaTableBuilder::new()
            .transfer_syntax("1.2.840.10008.1.2.1")
            .media_storage_sop_class_uid("1.2.840.10008.5.1.4.1.1.2")
            .media_storage_sop_instance_uid("1.2.3.4")
            .build()
            .expect("should build file meta table");

        InMemDicomObject::from_element_iter(elements).with_exact_meta(meta)
    }

    #[test]
    fn decode_image_signed_shifts_negative_hu_into_u16_space() {
        // Hounsfield units are negative for water/air; without the +32768
        // shift the u16 conversion would fail and drop the slice.
        let object = synthetic_object(1, &[-1000, 500], None, None, false);
        let image = VolumeLoader::decode_image(&object).expect("should decode signed image");
        assert_eq!(image.dim(), (1, 2));
        assert_eq!(image[[0, 0]], 31768); // -1000 + 32768
        assert_eq!(image[[0, 1]], 33268); // 500 + 32768
    }

    #[test]
    fn decode_image_signed_applies_modality_rescale_before_shift() {
        // Rescale intercept -1024 (typical CT): stored 0 -> -1024 HU,
        // stored 1024 -> 0 HU.
        let object = synthetic_object(1, &[0, 1024], Some((1.0, -1024.0)), None, false);
        let image = VolumeLoader::decode_image(&object).expect("should decode signed image");
        assert_eq!(image[[0, 0]], 31744); // -1024 + 32768
        assert_eq!(image[[0, 1]], 32768); // 0 + 32768
    }

    #[test]
    fn decode_image_signed_clamps_rescaled_values_outside_i16_range() {
        // Slope 100 pushes stored -2000 to -200000 HU, far outside the
        // i16 range the shift can represent; clamping to -32768 maps to 0.
        let object = synthetic_object(1, &[-2000], Some((100.0, 0.0)), None, false);
        let image = VolumeLoader::decode_image(&object).expect("should decode signed image");
        assert_eq!(image[[0, 0]], 0);
    }

    #[test]
    fn decode_image_unsigned_preserves_stored_values() {
        let object = synthetic_object(0, &[0, 32767], None, None, false);
        let image = VolumeLoader::decode_image(&object).expect("should decode unsigned image");
        assert_eq!(image.dim(), (1, 2));
        assert_eq!(image[[0, 0]], 0);
        assert_eq!(image[[0, 1]], 32767);
    }

    #[test]
    fn load_sets_signed_flag_from_pixel_representation() {
        let signed_objects = [synthetic_object(1, &[100], None, None, true)];
        let volume = VolumeLoader::load_from_dicom_objects(&signed_objects, SortBy::None)
            .expect("should load signed volume");
        assert!(volume.signed);

        let unsigned_objects = [synthetic_object(0, &[100], None, None, true)];
        let volume = VolumeLoader::load_from_dicom_objects(&unsigned_objects, SortBy::None)
            .expect("should load unsigned volume");
        assert!(!volume.signed);
    }

    #[test]
    fn load_sets_signed_flag_if_any_object_is_signed() {
        let objects = [
            synthetic_object(0, &[100], None, None, true),
            synthetic_object(1, &[100], None, None, true),
        ];
        let volume = VolumeLoader::load_from_dicom_objects(&objects, SortBy::None)
            .expect("should load volume");
        assert!(volume.signed);
    }

    #[test]
    fn load_extracts_default_window() {
        let objects = [synthetic_object(
            0,
            &[100],
            None,
            Some((&["40"], &["400"])),
            true,
        )];
        let volume = VolumeLoader::load_from_dicom_objects(&objects, SortBy::None)
            .expect("should load volume");
        assert_eq!(volume.default_window, Some((40.0, 400.0)));
    }

    #[test]
    fn load_default_window_is_none_when_not_declared() {
        let objects = [synthetic_object(0, &[100], None, None, true)];
        let volume = VolumeLoader::load_from_dicom_objects(&objects, SortBy::None)
            .expect("should load volume");
        assert_eq!(volume.default_window, None);
    }

    #[test]
    fn load_default_window_uses_first_of_multiple_windows() {
        let objects = [synthetic_object(
            0,
            &[100],
            None,
            Some((&["40", "100"], &["400", "800"])),
            true,
        )];
        let volume = VolumeLoader::load_from_dicom_objects(&objects, SortBy::None)
            .expect("should load volume");
        assert_eq!(volume.default_window, Some((40.0, 400.0)));
    }

    #[test]
    fn load_default_window_skips_objects_without_both_attributes() {
        // First object declares only a center (no width) — it must be
        // skipped in favor of the second object's complete window.
        let objects = [
            synthetic_object(0, &[100], None, Some((&["40"], &[])), true),
            synthetic_object(0, &[100], None, Some((&["100"], &["800"])), true),
        ];
        let volume = VolumeLoader::load_from_dicom_objects(&objects, SortBy::None)
            .expect("should load volume");
        assert_eq!(volume.default_window, Some((100.0, 800.0)));
    }
}
