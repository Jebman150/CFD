use std::{marker::PhantomData, sync::Arc};

use crate::maths::{datatypes::{FieldID, TensorType, ValueType}};

pub mod expr_ops;
pub mod expr_diff;

pub trait Expression {
    fn get_storage_type(&self) -> &StorageType;
    fn get_inner(&self) -> &Arc<ExprNode>;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StorageType {
    Temporary,
    Persistent {
        label: String,
    }
}

#[derive(Debug, Clone)]
pub struct Expr<T> {
    node: Arc<ExprNode>,
    storage_type: StorageType,
    _marker: PhantomData<T>
}

impl<T> Expr<T> {
    pub fn new(node: Arc<ExprNode>) -> Self {
        Self {
            node: node.clone(),
            storage_type: StorageType::Temporary,
            _marker: PhantomData
        }
    }

    pub fn ref_count(&self) -> usize {
        Arc::<ExprNode>::strong_count(&self.node)
    }

    pub fn persist(mut self, label: &str) -> Self {
        self.storage_type = StorageType::Persistent { label: label.to_string() };
        self
    }

    pub fn get_inner(&self) -> &Arc<ExprNode> {
        &self.node
    }
}

impl<T: TensorType> Expr<T> {
    pub fn from_kind(kind: ExprKind) -> Self {
        Self::new(Arc::new(ExprNode::new::<T>(kind)))
    }
}

#[derive(Debug, Clone)]
pub struct ExprNode {
    pub value_type: ValueType,
    pub kind: ExprKind,
}

impl ExprNode {
    pub fn new<T: TensorType>(kind: ExprKind) -> Self {
        Self {
            value_type: T::VALUE_TYPE,
            kind
        }
    }
}

#[derive(Debug, Clone)]
#[allow(dead_code)]
pub enum ExprKind {
    Field(FieldID, String),

    Divergence(Arc<ExprNode>),
    Laplacian(Arc<ExprNode>),
    Gradient(Arc<ExprNode>),

    Add(Arc<ExprNode>, Arc<ExprNode>),
    Sub(Arc<ExprNode>, Arc<ExprNode>),
    Mul(Arc<ExprNode>, Arc<ExprNode>),

    Neg(Arc<ExprNode>),
    Scale(Arc<ExprNode>, f32)
}

impl<T> Expression for Expr<T> {
    fn get_inner(&self) -> &Arc<ExprNode> {
        &self.node
    }

    fn get_storage_type(&self) -> &StorageType {
        &self.storage_type
    }
}