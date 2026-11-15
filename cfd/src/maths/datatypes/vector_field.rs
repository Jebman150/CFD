use std::{marker::PhantomData, sync::{Arc, atomic::Ordering}};

use crate::maths::{datatypes::FieldID, equations::TimeDerivative, expressions::{Expr, ExprNode, Expression, Scalar, StorageType, Vector}};



pub struct VectorField {
    name: String,
    pub field_id: FieldID,
    pub self_access: Arc<ExprNode>,
    storage_type: StorageType,
}

impl VectorField {
    pub fn new(name: &'static str) -> Self {
        let id = FieldID(super::NEXT_FIELD_ID.fetch_add(1, Ordering::Relaxed) as usize);

        Self {
            field_id: id,
            name: name.to_string(),
            self_access: Arc::new(ExprNode::Field(id, super::ValueType::Vector, name.to_string())),
            storage_type: StorageType::Persistent { label: name.to_string() },
        }
    }

    pub fn div(&self) -> Expr<Scalar> {
        Expr::<Scalar>::new(Arc::new(ExprNode::Divergence(self.self_access.clone())))
    }

    pub fn ddt(&self) -> TimeDerivative<Vector> {
        TimeDerivative::<Vector>::new(self.field_id)
    }
}

impl Expression for VectorField {
    fn get_output_type(&self) -> &crate::maths::expressions::StorageType {
        &self.storage_type
    }

    fn get_inner(&self) -> &Arc<ExprNode> {
        &self.self_access
    }
}