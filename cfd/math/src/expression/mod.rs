use std::{marker::PhantomData, sync::Arc};

use crate::{Field, constants::ConstantID, fields::{FieldID, dimensions::DimensionDisplay}, spaces::Space};

mod arithmetic;
pub mod differential_ops;

#[derive(Debug)]
pub enum Axis {
    X,
    Y,
    Time,
}

pub trait Expression {
    fn get_inner(&self) -> Arc<ExprKind>;
}

pub struct Expr<Domain: Space, T, D> {
    inner: Arc<ExprKind>,
    _domain: PhantomData<Domain>,
    _tensor: PhantomData<T>,
    _dimensions: PhantomData<D>
}

impl<Domain: Space, T, D> Expr<Domain, T, D> {
    pub fn new(inner: ExprKind) -> Self {
        Self {
            inner: Arc::new(inner),
            _domain: PhantomData,
            _tensor: PhantomData,
            _dimensions: PhantomData
        }
    }

    pub fn create_field(&self, name: &str) -> Field<Domain, T, D> {
        Field::new(name)
    }
}

impl<Domain: Space, T, D> Expression for Expr<Domain, T, D> {
    fn get_inner(&self) -> Arc<ExprKind> {
        self.inner.clone()
    }
}

pub enum ExprKind {
    Field(FieldID),
    Constant(ConstantID),

    Add(Arc<ExprKind>, Arc<ExprKind>),
    Sub(Arc<ExprKind>, Arc<ExprKind>),
    Mul(Arc<ExprKind>, Arc<ExprKind>),
    Div(Arc<ExprKind>, Arc<ExprKind>),

    Neg(Arc<ExprKind>),

    Derivative {
        expr: Arc<ExprKind>,
        axis: Axis,
        order: u8,
    },

    Divergence(Arc<ExprKind>),
    Gradient(Arc<ExprKind>),
    Laplacian(Arc<ExprKind>),
}

impl std::fmt::Display for Axis {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Axis::X => write!(f, "x"),
            Axis::Y => write!(f, "y"),
            Axis::Time => write!(f, "t"),
        }
    }
}

impl std::fmt::Display for ExprKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ExprKind::Field(field_id) => write!(f, "F{}", field_id.0),
            ExprKind::Constant(const_id) => write!(f, "C{}", const_id.0),
            ExprKind::Add(l, r) => write!(f, "{} + {}", l, r),
            ExprKind::Sub(l, r) => write!(f, "{} - {}", l, r),
            ExprKind::Mul(l, r) => write!(f, "{} * {}", l, r),
            ExprKind::Div(l, r) => write!(f, "{} / {}", l, r),
            ExprKind::Neg(expr) => write!(f, " -{} ", expr),
            ExprKind::Derivative { expr, axis, order } => match order {
                1 => write!(f, " ∂({})/∂{} ", expr, axis),
                _ => write!(f, " ∂^{}({})/∂^{}{} ", order, expr, order, axis)
            },
            ExprKind::Divergence(expr) => write!(f, "div({})", expr),
            ExprKind::Gradient(expr) => write!(f, "grad({})", expr),
            ExprKind::Laplacian(expr) => write!(f, "laplace({})", expr),
        }
    }
}

impl<Domain: Space, T, D: DimensionDisplay> Expr<Domain, T, D> {
    pub fn print_dim(&self) -> String {
        D::display_dimension()
    }
}

impl<Domain: Space, T, D> std::fmt::Display for Expr<Domain, T, D> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.inner)
    }
}