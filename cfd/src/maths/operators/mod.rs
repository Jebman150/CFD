use std::{marker::PhantomData, sync::Arc};

use crate::maths::{datatypes::FieldID, equations::{Equation, EquationLhs}, expressions::Expr};

pub mod operator_ops;
pub mod operator_diffs;

pub struct Operator<T> {
    node: Arc<OperatorNode>,
    field_id: FieldID,
    _marker: PhantomData<T>,
}

impl<T> Operator<T> {
    pub fn new(node: Arc<OperatorNode>, field_id: FieldID) -> Self {
        Self {
            node: node,
            field_id,
            _marker: PhantomData
        }
    }

    pub fn get_inner(&self) -> &Arc<OperatorNode> {
        &self.node
    }

    pub fn from_op(node: OperatorNode, field_id: FieldID) -> Self {
        Self::new(Arc::new(node), field_id)
    }

    pub fn equals(&self, rhs: Expr<T>) -> Equation<T> {
        Equation::new(
            EquationLhs::DiffOperator {
                node: self.get_inner().clone(),
                field_id: self.field_id,
            },
            rhs.get_inner().clone()
        )
    }
}

#[derive(Debug, PartialEq)]
#[allow(dead_code)]
pub enum OperatorNode {
    Field(FieldID),

    Divergence(Arc<OperatorNode>),
    Laplacian(Arc<OperatorNode>),
    Gradient(Arc<OperatorNode>),

    Add(Arc<OperatorNode>, Arc<OperatorNode>),
    Sub(Arc<OperatorNode>, Arc<OperatorNode>),

    Neg(Arc<OperatorNode>),
    Scale(Arc<OperatorNode>, f32)
}