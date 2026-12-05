use std::{collections::HashMap, sync::Arc};

use nalgebra::SVector;

use crate::mesh::PatchID;

pub struct BoundaryConditions<const D: usize, T> {
    pub conditions: HashMap<PatchID, Condition<D, T>>
}

impl<const D: usize, T> BoundaryConditions<D, T> {
    pub fn none() -> Self {
        Self {
            conditions: HashMap::new(),
        }
    }
}

pub enum Condition<const D: usize, T> {
    FixedValue(T),
    FixedFuncValue(Arc<dyn Fn(SVector<f32, D>) -> T + Send + Sync>),
    ZeroGradient,
}

impl<const D: usize, T> Condition<D, T> {
    #[inline]
    pub fn to_u8(&self) -> u8 {
        match self {
            Condition::FixedValue(_) => 0,
            Condition::FixedFuncValue(_) => 1,
            Condition::ZeroGradient => 2,
        }
    }
}