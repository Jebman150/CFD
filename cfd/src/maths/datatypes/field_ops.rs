use crate::maths::datatypes::TensorType;
use crate::maths::datatypes::field::Field;
use crate::maths::expressions::{Expr, ExprKind};

use crate::maths::datatypes::typing::{
    HasAdd,
    HasMul,
    HasSub
};


impl<T, Rhs> std::ops::Mul<&Field<Rhs>> for &Field<T>
where
    T: HasMul<Rhs> + TensorType,
    T::Output: TensorType,
    Rhs: TensorType
{
    type Output = Expr<T::Output>;

    fn mul(self, rhs: &Field<Rhs>) -> Self::Output {
        Expr::<T::Output>::from_kind(ExprKind::Mul(self.self_access.clone(), rhs.self_access.clone()))
    }
}

impl<T, Rhs> std::ops::Add<&Field<Rhs>> for &Field<T>
where
    T: HasAdd<Rhs> + TensorType,
    T::Output: TensorType,
    Rhs: TensorType
{
    type Output = Expr<T::Output>;

    fn add(self, rhs: &Field<Rhs>) -> Self::Output {
        Expr::<T::Output>::from_kind(ExprKind::Add(self.self_access.clone(), rhs.self_access.clone()))
    }
}

impl<T, Rhs> std::ops::Sub<&Field<Rhs>> for &Field<T>
where
    T: HasSub<Rhs> + TensorType,
    T::Output: TensorType,
    Rhs: TensorType
{
    type Output = Expr<T::Output>;

    fn sub(self, rhs: &Field<Rhs>) -> Self::Output {
        Expr::<T::Output>::from_kind(ExprKind::Sub(self.self_access.clone(), rhs.self_access.clone()))
    }
}

impl<T> std::ops::Neg for &Field<T>
where
    T: TensorType
{
    type Output = Expr<T>;

    fn neg(self) -> Self::Output {
        Self::Output::from_kind(ExprKind::Neg(self.self_access.clone()))
    }
}

impl<T> std::ops::Mul<&Field<T>> for f32
where
    T: TensorType
{
    type Output = Expr<T>;

    fn mul(self, rhs: &Field<T>) -> Self::Output {
        Self::Output::from_kind(ExprKind::Scale(rhs.self_access.clone(), self))
    }
}