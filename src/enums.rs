#[derive(Clone, Copy, Debug)]
pub enum Orientation {
    Axial = 0,
    Coronal = 1,
    Sagittal = 2,
}

#[derive(Clone, Copy, Default, Debug)]
pub enum Interpolation {
    Linear,
    #[default]
    None,
}

#[derive(Default, Clone, Copy, Debug)]
pub enum SortBy {
    #[default]
    ImagePositionPatient,
    TablePosition,
    InstanceNumber,
    None,
}
