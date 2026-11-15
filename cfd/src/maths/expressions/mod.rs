use std::{marker::PhantomData, sync::Arc};

use crate::maths::datatypes::{FieldID, ValueType};

#[derive(Debug)]
pub struct Scalar;

#[derive(Debug)]
pub struct Vector;

pub trait Expression {
    fn get_output_type(&self) -> &StorageType;
    fn get_inner(&self) -> &Arc<ExprNode>;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StorageType {
    Temporary,
    Persistent {
        label: String,
    }
}

#[derive(Debug)]
pub struct Expr<T> {
    node: Arc<ExprNode>,
    output_type: StorageType,
    _marker: PhantomData<T>,
}

impl<T> Expr<T> {
    pub fn new(node: Arc<ExprNode>) -> Self {
        Self {
            node: node.clone(),
            output_type: StorageType::Temporary,
            _marker: PhantomData
        }
    }

    pub fn ref_count(&self) -> usize {
        Arc::<ExprNode>::strong_count(&self.node)
    }

    pub fn persist(mut self, label: &str) -> Self {
        self.output_type = StorageType::Persistent { label: label.to_string() };
        self
    }

    pub fn get_inner(&self) -> &Arc<ExprNode> {
        &self.node
    }
}

#[derive(Debug)]
#[allow(dead_code)]
pub enum ExprNode {
    Field(FieldID, ValueType, String),

    Divergence(Arc<ExprNode>),
    Laplacian(Arc<ExprNode>),
    Gradient(Arc<ExprNode>)
}

impl<T> Expression for Expr<T> {
    fn get_inner(&self) -> &Arc<ExprNode> {
        &self.node
    }

    fn get_output_type(&self) -> &StorageType {
        &self.output_type
    }
}

impl Expr<Scalar> {
    pub fn laplacian(&self) -> Expr<Scalar> {
        Expr::<Scalar>::new(Arc::new(ExprNode::Laplacian(self.node.clone())))
    }

    pub fn grad(&self) -> Expr<Vector> {
        Expr::<Vector>::new(Arc::new(ExprNode::Gradient(self.node.clone())))
    }
}