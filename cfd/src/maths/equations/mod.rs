use std::{marker::PhantomData, sync::Arc};

use crate::maths::{datatypes::{FieldID, ValueType}, expressions::{ExprNode, Expression, Scalar, Vector}};

pub trait EquationDef {
    fn get_rhs(&self) -> &Arc<ExprNode>;
    fn get_value_type(&self) -> ValueType;
    fn get_dependent_field(&self) -> FieldID;
}

pub struct Equation<T> {
    dependent_field: FieldID,
    rhs: Arc<ExprNode>,
    _marker: PhantomData<T>
}

impl EquationDef for Equation<Scalar> {
    fn get_rhs(&self) -> &Arc<ExprNode> {
        &self.rhs
    }
    
    fn get_value_type(&self) -> ValueType {
        ValueType::Scalar
    }
    
    fn get_dependent_field(&self) -> FieldID {
        self.dependent_field
    }
}

impl EquationDef for Equation<Vector> {
    fn get_rhs(&self) -> &Arc<ExprNode> {
        &self.rhs
    }
    
    fn get_value_type(&self) -> ValueType {
        ValueType::Vector
    }
    
    fn get_dependent_field(&self) -> FieldID {
        self.dependent_field
    }
}

pub struct TimeDerivative<T> {
    field_id: FieldID,
    _marker: PhantomData<T>
}

impl<T> TimeDerivative<T> {
    pub fn new(field: FieldID) -> Self {
        Self {
            field_id: field,
            _marker: PhantomData
        }
    }

    pub fn equals(self, rhs: &dyn Expression) -> Equation<T> {
        Equation {
            dependent_field: self.field_id,
            rhs: rhs.get_inner().clone(),
            _marker: PhantomData
        }
    }
}