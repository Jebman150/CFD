use std::{marker::PhantomData, sync::Arc};

use crate::maths::{datatypes::{FieldID, ValueType, typing::{Scalar, Vector}}, expressions::{Expr, ExprNode}, operators::OperatorNode};

pub trait EquationDef {
    fn get_rhs(&self) -> &Arc<ExprNode>;
    fn get_lhs(&self) -> &EquationLhs;
    fn get_value_type(&self) -> ValueType;
}

pub struct Equation<T> {
    lhs: EquationLhs,
    rhs: Arc<ExprNode>,
    _marker: PhantomData<T>
}

impl<T> Equation<T> {
    pub fn new(lhs: EquationLhs, rhs: Arc<ExprNode>) -> Self {
        Self {
            lhs,
            rhs,
            _marker: PhantomData
        }
    }
}

impl EquationDef for Equation<Scalar> {
    fn get_rhs(&self) -> &Arc<ExprNode> {
        &self.rhs
    }
    
    fn get_value_type(&self) -> ValueType {
        ValueType::Scalar
    }

    fn get_lhs(&self) -> &EquationLhs {
        &self.lhs
    }
}

impl EquationDef for Equation<Vector> {
    fn get_rhs(&self) -> &Arc<ExprNode> {
        &self.rhs
    }
    
    fn get_value_type(&self) -> ValueType {
        ValueType::Vector
    }

    fn get_lhs(&self) -> &EquationLhs {
        &self.lhs
    }
}

#[derive(Debug)]
pub enum EquationLhs {
    TimeDerivative {
        field_id: FieldID,
    },

    DiffOperator {
        field_id: FieldID,
        node: Arc<OperatorNode>,
    },

    Assignment {
        field_id: FieldID,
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

    pub fn equals(self, rhs: Expr<T>) -> Equation<T> {
        Equation {
            lhs: EquationLhs::TimeDerivative { field_id: self.field_id },
            rhs: rhs.get_inner().clone(),
            _marker: PhantomData
        }
    }
}