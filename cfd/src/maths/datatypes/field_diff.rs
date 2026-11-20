use std::sync::Arc;

use crate::maths::{datatypes::{TensorType, field::Field}, expressions::{Expr, ExprKind}, operators::{Operator, OperatorNode}};

use super::typing::{
    HasDivergence,
    HasGradient,
    HasLaplacian
};

impl<T> Field<T>
where
    T: HasDivergence + TensorType,
    T::Output: TensorType
{
    pub fn div(&self) -> Expr<T::Output> {
        Expr::<T::Output>::from_kind(ExprKind::Divergence(self.self_access.clone()))
    }

    pub fn div_op(&self) -> Operator<T::Output> {
        Operator::<T::Output>::new(Arc::new(OperatorNode::Divergence(self.self_op_access.clone())), self.field_id)
    }
}

impl<T> Field<T>
where
    T: HasGradient + TensorType,
    T::Output: TensorType
{
    pub fn grad(&self) -> Expr<T::Output> {
        Expr::<T::Output>::from_kind(ExprKind::Gradient(self.self_access.clone()))
    }

    pub fn grad_op(&self) -> Operator<T::Output> {
        Operator::<T::Output>::new(Arc::new(OperatorNode::Gradient(self.self_op_access.clone())), self.field_id)
    }
}

impl<T> Field<T>
where
    T: HasLaplacian + TensorType,
    T::Output: TensorType
{
    pub fn laplacian(&self) -> Expr<T::Output> {
        Expr::<T::Output>::from_kind(ExprKind::Laplacian(self.self_access.clone()))
    }

    pub fn laplacian_op(&self) -> Operator<T::Output> {
        Operator::<T::Output>::new(Arc::new(OperatorNode::Laplacian(self.self_op_access.clone())), self.field_id)
    }
}