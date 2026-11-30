use std::marker::PhantomData;
use unique_id::global_id;

use crate::{Expr, expression::ExprKind, spaces::Space};

global_id!(ConstantID);

#[derive(Clone, Debug)]
pub struct Constant<T, D> {
    pub id: ConstantID,
    pub name: String,
    _tensor: PhantomData<T>,
    _dimension: PhantomData<D>
}

impl<T, D> Constant<T, D> {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            id: ConstantID::new(),
            name: name.into(),
            _tensor: PhantomData,
            _dimension: PhantomData
        }
    }

    pub fn expr<S: Space>(&self) -> Expr<S, T, D> {
        Expr::new(ExprKind::Constant(self.id.clone()))
    }
}