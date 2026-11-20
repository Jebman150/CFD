use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_FIELD_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, PartialEq, Eq, Clone, Copy, Hash)]
pub struct FieldID(pub usize);

impl FieldID {
    pub fn new() -> Self {
        FieldID(NEXT_FIELD_ID.fetch_add(1, Ordering::Relaxed) as usize)
    }
}

pub mod typing;

pub mod field;
pub mod field_diff;
pub mod field_ops;


#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ValueType {
    Scalar,
    Vector,
    Matrix
}

pub trait TensorType: std::fmt::Debug + Clone + Copy {
    type Datatype: std::fmt::Debug + Clone + Copy;
    const VALUE_TYPE: ValueType;
}

impl TensorType for typing::Scalar {
    const VALUE_TYPE: ValueType = ValueType::Scalar;
    type Datatype = [f32; 1]; 
}

impl TensorType for typing::Vector {
    const VALUE_TYPE: ValueType = ValueType::Vector;
    type Datatype = [f32; 2]; 
}

impl TensorType for typing::Matrix {
    const VALUE_TYPE: ValueType = ValueType::Matrix;
    type Datatype = [f32; 4]; 
}

