use crate::{Expr, expression::{ExprKind, Expression}, fields::dimensions::{DimDiv, DimMul}, spaces::Space, tensor::{TensorValue, arithmetic::*}};

impl<S: Space, T, D> std::ops::Add<Expr<S, T, D>> for Expr<S, T, D>
where
    T: HasAdd<T> + TensorValue,
    T::Output: TensorValue
{
    type Output = Expr<S, T::Output, D>;

    fn add(self, rhs: Expr<S, T, D>) -> Self::Output {
        Expr::new(ExprKind::Add(self.get_inner(), rhs.get_inner()))
    }
}

impl<S: Space, T, D> std::ops::Sub<Expr<S, T, D>> for Expr<S, T, D>
where
    T: HasSub<T> + TensorValue,
    T::Output: TensorValue
{
    type Output = Expr<S, T::Output, D>;

    fn sub(self, rhs: Expr<S, T, D>) -> Self::Output {
        Expr::new(ExprKind::Sub(self.get_inner(), rhs.get_inner()))
    }
}

impl<S: Space, T1, T2, D1, D2> std::ops::Mul<Expr<S, T2, D2>> for Expr<S, T1, D1> 
where
    D1: DimMul<D2>,
    T1: HasMul<T2> + TensorValue,
    T1::Output: TensorValue,
    T2: TensorValue
{
    type Output = Expr<S, T1::Output, <D1 as DimMul<D2>>::Output>;

    fn mul(self, rhs: Expr<S, T2, D2>) -> Self::Output {
        Expr::new(ExprKind::Mul(self.get_inner(), rhs.get_inner()))
    }
}

impl<S: Space, T1, T2, D1, D2> std::ops::Div<Expr<S, T2, D2>> for Expr<S, T1, D1> 
where
    D1: DimDiv<D2>,
    T1: HasDiv<T2> + TensorValue,
    T1::Output: TensorValue,
    T2: TensorValue,
{
    type Output = Expr<S, T1::Output, <D1 as DimDiv<D2>>::Output>;

    fn div(self, rhs: Expr<S, T2, D2>) -> Self::Output {
        Expr::new(ExprKind::Mul(self.get_inner(), rhs.get_inner()))
    }
}

impl<S: Space, T, D> std::ops::Neg for Expr<S, T, D> {
    type Output = Expr<S, T, D>;

    fn neg(self) -> Self::Output {
        Expr::new(ExprKind::Neg(self.get_inner()))
    }
}