use std::collections::HashMap;

use nalgebra::SVector;

use crate::fields::Location;

mod export;

use super::topology::*;
use super::geometry::*;

#[derive(Clone, Debug)]
pub struct Mesh<const D: usize> {
    pub points: Vec<Point<D>>,
    pub faces: Vec<Face>,
    pub cells: Vec<Cell<D>>,

    pub cell_geometries: Vec<CellGeometry<D>>,
    pub face_geometries: Vec<FaceGeometry<D>>,

    pub cell_indices: HashMap<CellID, usize>,
    pub face_indices: HashMap<FaceID, usize>,
    pub point_indices: HashMap<PointID, usize>,
    pub patch_indices: HashMap<PatchID, usize>,

    pub boundary_patches: Vec<BoundaryPatch>,
}

impl<const D: usize> Mesh<D> {
    pub fn number_of_cells(&self) -> usize {
        self.cells.len()
    }

    pub fn number_of_faces(&self) -> usize {
        self.faces.len()
    }

    pub fn number_of_points(&self) -> usize {
        self.points.len()
    }

    pub fn entity_count<A: Location>(&self) -> usize {
        match A::MARKER {
            crate::fields::LocationMarker::Cell => self.number_of_cells(),
            crate::fields::LocationMarker::Face => self.number_of_faces(),
            crate::fields::LocationMarker::Point => self.number_of_points(),
        }
    }

    pub fn idx_to_coord<A: Location>(&self, i: usize) -> SVector<f32, D> {
        match A::MARKER {
            crate::fields::LocationMarker::Cell => {
                self.cell_geometries[i].center
            },
            crate::fields::LocationMarker::Face => {
                self.face_geometries[i].center
            },
            crate::fields::LocationMarker::Point => {
                self.points[i].position
            },
        }
    }
}

