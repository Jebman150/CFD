use nalgebra::SVector;
use unique_id::global_id;

global_id!(PointID);
global_id!(FaceID);
global_id!(CellID);
global_id!(PatchID);

#[derive(Clone, Debug)]
pub struct Cell<const D: usize> {
    pub id: CellID,
    pub faces: Vec<FaceID>,
}

impl<const D: usize> Cell<D> {
    pub fn new() -> Self {
        Self {
            id: CellID::new(),
            faces: Vec::new(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Face {
    pub id: FaceID,
    pub points: Vec<PointID>,

    pub owner: CellID,
    pub neighbour: Option<CellID>,
    pub patch: Option<PatchID>,
}

impl Face {
    pub fn new(owner: CellID, points: Vec<PointID>, neighbour: Option<CellID>) -> Self {
        Self {
            id: FaceID::new(),
            points,
            owner,
            neighbour: neighbour,
            patch: None,
        }
    }

    pub fn boundary_face(owner: CellID, points: Vec<PointID>, patch: PatchID) -> Self {
        Self {
            id: FaceID::new(),
            points,
            owner,
            neighbour: None,
            patch: Some(patch),
        }
    }
}

#[derive(Clone, Debug)]
pub struct BoundaryPatch {
    pub id: PatchID,
    pub name: String,
    pub faces: Vec<FaceID>,
}

impl BoundaryPatch {
    pub fn new(name: &str, faces: Vec<FaceID>) -> Self {
        Self {
            id: PatchID::new(),
            name: name.to_string(),
            faces
        }
    }

    pub fn add_face(&mut self, face: FaceID) {
        self.faces.push(face);
    }
}

#[derive(Clone, Debug)]
pub struct Point<const D: usize> {
    pub id: PointID,
    pub position: SVector<f32, D>,
}

impl<const D: usize> std::ops::Sub<&Point<D>> for &Point<D>
where
{
    type Output = SVector<f32, D>;

    fn sub(self, rhs: &Point<D>) -> Self::Output {
        self.position - rhs.position
    }
}

impl<const D: usize> Point<D> {
    pub fn new(position: [f32; D]) -> Self {
        Self {
            id: PointID::new(),
            position: SVector::from_row_slice(&position)
        }
    }
}

pub type Point1D = Point<1>;
pub type Point2D = Point<2>;
