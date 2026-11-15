use std::sync::atomic::Ordering;

use crate::maths::datatypes::FieldID;



pub struct ScalarField {
    pub id: FieldID,
}

impl ScalarField {
    pub fn new() -> Self {
        let id = super::NEXT_FIELD_ID.fetch_add(1, Ordering::Relaxed);
        Self {
            id: FieldID(id as usize)
        }
    }
}