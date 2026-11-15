use crate::{DiscretizationScheme, Grid, execution_planner::execution_plan::BufferID, maths::datatypes::ValueType};

pub struct BufferStorageLayout {
    pub buffers: Vec<DiscretizedBuffer>,
}

#[derive(Debug)]
pub struct DiscretizedBuffer {
    pub buffer_id: BufferID,

    pub layout: BufferLayout
}

#[derive(Debug)]
pub struct BufferMetadata {
    pub location: FieldLocation,
    pub shape: [usize; 2],
    pub strides: [usize; 2]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Axis {
    X,
    Y
}

#[derive(Debug)]
pub enum FieldLocation {
    Cell,
    Face(Axis),
    Vertex,
}

#[derive(Debug)]
pub enum BufferLayout {
    Scalar {
        meta: BufferMetadata
    },
    Vector {
        components: [BufferMetadata; 2]
    }
}

impl BufferLayout {
    pub fn from_type(value_type: ValueType, scheme: &DiscretizationScheme, grid: &Grid) -> Self {
        match (value_type, scheme) {
            (ValueType::Scalar, DiscretizationScheme::StaggeredGrid) => {
                Self::Scalar { meta: BufferMetadata {
                    location: FieldLocation::Cell,
                    shape: [grid.nx, grid.ny],
                    strides: [1, grid.nx]
                }}
            },
            (ValueType::Vector, DiscretizationScheme::StaggeredGrid) => {
                Self::Vector { components: [
                    BufferMetadata {
                        location: FieldLocation::Face(Axis::X),
                        shape: [grid.nx + 1, grid.ny],
                        strides: [1, grid.nx + 1],
                    },
                    BufferMetadata {
                        location: FieldLocation::Face(Axis::X),
                        shape: [grid.nx, grid.ny + 1],
                        strides: [1, grid.nx],
                    }
                ]}
            },
        }
    }
}



