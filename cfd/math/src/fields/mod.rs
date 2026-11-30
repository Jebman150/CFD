use std::marker::PhantomData;
use unique_id::global_id;

use crate::{expression::{Expr, ExprKind}, spaces::Space};

pub mod dimensions;

global_id!(FieldID);


#[derive(Clone, Debug)]
pub struct Field<Domain: Space, Value, D> {
    pub id: FieldID,
    pub name: String,
    _domain: PhantomData<Domain>,
    _value: PhantomData<Value>,
    _dimension: PhantomData<D>,
}

impl<Domain: Space, T, D> Field<Domain, T, D> {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            id: FieldID::new(),
            name: name.into(),
            _domain: PhantomData,
            _value: PhantomData,
            _dimension: PhantomData,
        }
    }

    pub fn expr(&self) -> Expr<Domain, T, D> {
        Expr::new(ExprKind::Field(self.id.clone()))
    }
}