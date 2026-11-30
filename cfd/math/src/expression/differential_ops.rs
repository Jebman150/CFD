use crate::{Axis, Expr, expression::{ExprKind, Expression}, fields::dimensions::{DimDerivative, TimeAxis, X, Y}, spaces::Space, tensor::differentiation::*};

pub fn div<Domain, T, D>(input: Expr<Domain, T, D>) -> Expr<Domain, T::Output, <D as DimDerivative<X>>::Output>
where
    Domain: Space,
    T: HasDivergence<Domain>,
    D: DimDerivative<X>,
    <D as DimDerivative<X>>::Output: DimDerivative<X>,
{
    Expr::new(ExprKind::Divergence(input.get_inner()))
}

pub fn grad<Domain, T, D>(input: Expr<Domain, T, D>) -> Expr<Domain, T::Output, <D as DimDerivative<X>>::Output>
where
    Domain: Space,
    T: HasGradient<Domain>,
    D: DimDerivative<X>,
    <D as DimDerivative<X>>::Output: DimDerivative<X>,
{
    Expr::new(ExprKind::Divergence(input.get_inner()))
}

pub fn laplacian<Domain, T, D>(input: Expr<Domain, T, D>) -> Expr<Domain, T::Output, <<D as DimDerivative<X>>::Output as DimDerivative<X>>::Output>
where
    Domain: Space,
    T: HasLaplacian<Domain>,
    D: DimDerivative<X>,
    <D as DimDerivative<X>>::Output: DimDerivative<X>,
{
    Expr::new(ExprKind::Divergence(input.get_inner()))
}

pub fn dx<S: Space, T, D>(e: Expr<S, T, D>) -> Expr<S, T, <D as DimDerivative<X>>::Output>
where
    D: DimDerivative<X>,
{
    Expr::new(ExprKind::Derivative {
        expr: e.get_inner(),
        axis: Axis::X,
        order: 1,
    })
}

pub fn dxx<S: Space, T, D>(e: Expr<S, T, D>) -> Expr<S, T, <<D as DimDerivative<X>>::Output as DimDerivative<X>>::Output>
where
    D: DimDerivative<X>,
    <D as DimDerivative<X>>::Output: DimDerivative<X>,
{
    Expr::new(ExprKind::Derivative {
        expr: e.get_inner(),
        axis: Axis::X,
        order: 2,
    })
}

pub fn dy<S: Space, T, D>(e: Expr<S, T, D>) -> Expr<S, T, <D as DimDerivative<Y>>::Output>
where
    D: DimDerivative<Y>,
{
    Expr::new(ExprKind::Derivative {
        expr: e.get_inner(),
        axis: Axis::Y,
        order: 1,
    })
}

pub fn dyy<S: Space, T, D>(e: Expr<S, T, D>) -> Expr<S, T, <<D as DimDerivative<Y>>::Output as DimDerivative<Y>>::Output>
where
    D: DimDerivative<Y>,
    <D as DimDerivative<Y>>::Output: DimDerivative<Y>,
{
    Expr::new(ExprKind::Derivative {
        expr: e.get_inner(),
        axis: Axis::Y,
        order: 2,
    })
}

pub fn ddt<S: Space, T, D>(e: Expr<S, T, D>) -> Expr<S, T, <D as DimDerivative<TimeAxis>>::Output>
where
    D: DimDerivative<TimeAxis>,
{
    Expr::new(ExprKind::Derivative {
        expr: e.get_inner(),
        axis: Axis::Time,
        order: 1,
    })
}