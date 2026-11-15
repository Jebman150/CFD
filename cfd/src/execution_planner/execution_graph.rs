use std::sync::atomic::{AtomicU64, Ordering};

use crate::maths::{datatypes::{FieldID, ValueType}, expressions::StorageType};

static NEXT_NODE_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, PartialEq, Eq, Clone, Copy, Hash)]
pub struct NodeID(pub usize);

#[derive(Debug, Clone)]
pub struct ExecutionNode {
    pub id: NodeID,
    pub operation: Operation,
    pub inputs: Vec<NodeID>,
    pub output_type: StorageType,
}

#[derive(Debug, Clone)]
pub enum Operation {
    Input(FieldID, ValueType),
    Divergence,
    Laplacian,
    Gradient,

    TimeIntegrator(FieldID, ValueType),
}

impl Operation {
    pub fn get_output_dims(&self) -> usize {
        match self {
            Operation::Input(_, val_type) => match val_type {
                ValueType::Scalar => 1,
                ValueType::Vector => 2,
            },
            Operation::Divergence => 1,
            Operation::Laplacian => 1,
            Operation::Gradient => 2,
            Operation::TimeIntegrator(_, val_type) => match val_type {
                ValueType::Scalar => 1,
                ValueType::Vector => 2,
            },
        }
    }

    pub fn get_output_type(&self) -> ValueType {
        match self {
            Operation::Input(_, val_type) => *val_type,
            Operation::Divergence => ValueType::Scalar,
            Operation::Laplacian => ValueType::Scalar,
            Operation::Gradient => ValueType::Vector,
            Operation::TimeIntegrator(_, val_type) => *val_type
        }
    }
}

#[derive(Debug)]
pub struct ExecutionGraph {
    pub nodes: Vec<ExecutionNode>,
    pub outputs: Vec<NodeID>,
}

impl ExecutionGraph {
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            outputs: Vec::new(),
        }
    }
    pub fn add_node(&mut self, operation: Operation, inputs: Vec<NodeID>, output_type: StorageType) -> NodeID {
        let id = NodeID(NEXT_NODE_ID.fetch_add(1, Ordering::Relaxed) as usize);
        self.nodes.push(ExecutionNode {
            id,
            operation,
            inputs,
            output_type
        });
        id
    }

    pub fn print(&self) {
        for node in self.nodes.iter() {
            println!("Node ({}): {:?} on inputs {:?}", node.id.0, node.operation, node.inputs);
        }
        for node in self.outputs.iter() {
            println!("Output node {}", node.0);
        }
    }
}