use nalgebra::SVector;


#[derive(Clone, Debug)]
pub struct CellGeometry<const D: usize> {
    pub center: SVector<f32, D>,
    pub volume: f32,
}

#[derive(Clone, Debug)]
pub struct FaceGeometry<const D: usize> {
    pub center: SVector<f32, D>,
    pub area: f32,
    pub normal: SVector<f32, D>,
}

#[derive(Clone, Debug)]
pub struct GhostCellGeometry<const D: usize> {
    pub owner_cell: usize,
    pub face_cell: usize,
    pub center: SVector<f32, D>,
}