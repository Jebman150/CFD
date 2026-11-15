use std::sync::atomic::AtomicU64;

static NEXT_FIELD_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, PartialEq, Eq, Clone, Copy, Hash)]
pub struct FieldID(pub usize);

pub mod scalar_field;
pub mod vector_field;
pub mod dimensioned_scalar;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueType {
    Scalar,
    Vector
}