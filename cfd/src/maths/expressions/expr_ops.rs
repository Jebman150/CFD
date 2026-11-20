use crate::maths::datatypes::TensorType;
use crate::maths::expressions::{Expr, ExprKind};

use crate::maths::datatypes::typing::{
    HasAdd,
    HasMul,
    HasSub
};


impl<T, Rhs> std::ops::Mul<&Expr<Rhs>> for &Expr<T>
where
    T: HasMul<Rhs> + TensorType,
    T::Output: TensorType
{
    type Output = Expr<T::Output>;

    fn mul(self, rhs: &Expr<Rhs>) -> Self::Output {
        Expr::<T::Output>::from_kind(ExprKind::Mul(self.get_inner().clone(), rhs.get_inner().clone()))
    }
}

impl<T, Rhs> std::ops::Add<&Expr<Rhs>> for &Expr<T>
where
    T: HasAdd<Rhs> + TensorType,
    T::Output: TensorType
{
    type Output = Expr<T::Output>;

    fn add(self, rhs: &Expr<Rhs>) -> Self::Output {
        Expr::<T::Output>::from_kind(ExprKind::Add(self.get_inner().clone(), rhs.get_inner().clone()))
    }
}

impl<T, Rhs> std::ops::Sub<&Expr<Rhs>> for &Expr<T>
where
    T: HasSub<Rhs> + TensorType,
    T::Output: TensorType
{
    type Output = Expr<T::Output>;

    fn sub(self, rhs: &Expr<Rhs>) -> Self::Output {
        Expr::<T::Output>::from_kind(ExprKind::Sub(self.get_inner().clone(), rhs.get_inner().clone()))
    }
}

impl<T> std::ops::Neg for &Expr<T>
where
    T: TensorType
{
    type Output = Expr<T>;

    fn neg(self) -> Self::Output {
        Self::Output::from_kind(ExprKind::Neg(self.get_inner().clone()))
    }
}

impl<T> std::ops::Mul<&Expr<T>> for f32
where
    T: TensorType
{
    type Output = Expr<T>;

    fn mul(self, rhs: &Expr<T>) -> Self::Output {
        Self::Output::from_kind(ExprKind::Scale(rhs.get_inner().clone(), self))
    }
}