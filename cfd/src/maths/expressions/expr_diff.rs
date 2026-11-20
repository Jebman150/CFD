use crate::maths::datatypes::TensorType;
use crate::maths::expressions::{Expr, ExprKind};

use crate::maths::datatypes::typing::{
    HasDivergence,
    HasGradient,
    HasLaplacian
};

impl<T> Expr<T>
where
    T: HasDivergence + TensorType,
    T::Output: TensorType
{
    pub fn div(&self) -> Expr<T::Output> {
        Expr::<T::Output>::from_kind(ExprKind::Divergence(self.get_inner().clone()))
    }
}

impl<T> Expr<T>
where
    T: HasGradient + TensorType,
    T::Output: TensorType
{
    pub fn grad(&self) -> Expr<T::Output> {
        Expr::<T::Output>::from_kind(ExprKind::Gradient(self.get_inner().clone()))
    }
}

impl<T> Expr<T>
where
    T: HasLaplacian + TensorType,
    T::Output: TensorType
{
    pub fn laplacian(&self) -> Expr<T::Output> {
        Expr::<T::Output>::from_kind(ExprKind::Laplacian(self.get_inner().clone()))
    }
}