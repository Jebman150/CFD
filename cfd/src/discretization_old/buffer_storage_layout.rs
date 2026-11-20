use crate::{execution_planner::execution_plan::BufferID, maths::datatypes::ValueType};

pub struct BufferStorageLayout {
    pub buffers: Vec<DiscretizedBuffer>,
}

#[derive(Debug)]
pub struct DiscreteValue {
    pub value_type: ValueType,
    pub components: Vec<DiscreteComponent>,
}

#[derive(Debug)]
pub struct DiscreteComponent {
    pub location: Location,
    pub basis: Basis,
    pub shape: ComponentShape,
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
    },
    Matrix {
        components: [BufferMetadata; 4]
    }
}

