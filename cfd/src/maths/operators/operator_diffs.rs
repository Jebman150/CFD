use std::sync::Arc;

use crate::maths::{datatypes::{TensorType}, operators::{Operator, OperatorNode}};

use crate::maths::datatypes::typing::{
    HasDivergence,
    HasGradient,
    HasLaplacian
};

impl<T> Operator<T>
where
    T: HasDivergence + TensorType,
    T::Output: TensorType
{
    pub fn div(&self) -> Operator<T::Output> {
        Operator::<T::Output>::new(Arc::new(OperatorNode::Divergence(self.get_inner().clone())), self.field_id)
    }
}

impl<T> Operator<T>
where
    T: HasGradient + TensorType,
    T::Output: TensorType
{
    pub fn grad(&self) -> Operator<T::Output> {
        Operator::<T::Output>::new(Arc::new(OperatorNode::Gradient(self.get_inner().clone())), self.field_id)
    }
}

impl<T> Operator<T>
where
    T: HasLaplacian + TensorType,
    T::Output: TensorType
{
    pub fn laplacian(&self) -> Operator<T::Output> {
        Operator::<T::Output>::new(Arc::new(OperatorNode::Laplacian(self.get_inner().clone())), self.field_id)
    }
}