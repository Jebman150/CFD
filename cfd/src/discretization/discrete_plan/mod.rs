use std::{collections::HashMap, sync::{Arc, atomic::{AtomicU64, Ordering}}};

use crate::{execution_planner::execution_plan::{BufferID, NodeID, Operation}, maths::{datatypes::{FieldID, ValueType}, operators::OperatorNode}};

static DOF_SPACE_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, PartialEq, Eq, Clone, Copy, Hash)]
pub struct DofSpaceID(pub usize);

impl DofSpaceID {
    pub fn new() -> Self {
        DofSpaceID(DOF_SPACE_ID.fetch_add(1, Ordering::Relaxed) as usize)
    }
}

pub struct DiscretePlan {
    pub nodes: Vec<DiscreteNode>,
    pub buffers: HashMap<BufferID, DiscreteBuffer>,
}

pub struct DiscreteNode {
    pub id: NodeID,
    pub operation: DiscreteOperation,
    pub input_buffers: Vec<BufferID>,
    pub output_buffer: BufferID,
}

#[derive(Debug)]
pub struct DiscreteBuffer {
    pub id: BufferID,
    pub representation: DiscreteValue,
}

#[derive(Debug, Clone)]
pub struct DiscreteValue {
    pub components: Vec<DofSpaceID>,
}

impl DiscreteValue {
    pub fn get_value_type(&self) -> ValueType {
        match self.components.len() {
            1 => ValueType::Scalar,
            2 => ValueType::Vector,
            4 => ValueType::Matrix,
            _ => panic!("Invalid dimensions of discrete value ({})!", self.components.len())
        }
    }
}

#[derive(Debug)]
pub struct DofSpace {
    pub id: DofSpaceID,
    pub entity: EntityKind,
    pub basis: Option<Basis>,
}

#[derive(Debug, PartialEq, Eq, Hash, Clone, Copy)]
pub enum EntityKind {
    Cell,
    Face(Axis),
    Vertex,
}

#[derive(Debug, PartialEq, Eq, Hash, Clone, Copy)]
pub enum Axis {
    X,
    Y,
}

#[derive(Debug)]
pub enum Basis {
    
}

#[derive(Debug)]
pub enum DiscreteOperation {
    Divergence,
    Laplacian,
    Gradient,

    SolvePDE(Arc<OperatorNode>),
    TimeIntegrator(FieldID),
    Assign,

    Interpolate{
        comp_to_space: Vec<(usize, DofSpaceID)>,
    },

    Add,
    Sub,
    Mul,

    Scale(f32),
    Neg
}

impl DiscreteOperation {
    pub fn transform(op: Operation) -> anyhow::Result<Option<DiscreteOperation>> {
        match op {
            Operation::Input(..) => Ok(None),
            Operation::Divergence => Ok(Some(Self::Divergence)),
            Operation::Laplacian => Ok(Some(Self::Laplacian)),
            Operation::Gradient => Ok(Some(Self::Gradient)),
            Operation::SolvePDE(operator_node) => Ok(Some(Self::SolvePDE(operator_node))),
            Operation::TimeIntegrator(field_id) => Ok(Some(Self::TimeIntegrator(field_id))),
            Operation::Add => Ok(Some(Self::Add)),
            Operation::Sub => Ok(Some(Self::Sub)),
            Operation::Mul => Ok(Some(Self::Mul)),
            Operation::Scale(f) => Ok(Some(Self::Scale(f))),
            Operation::Neg => Ok(Some(Self::Neg)),
            Operation::Assign => Ok(Some(Self::Assign)),
        }
    }
}

impl crate::logging::Dottable for DiscretePlan {
    fn to_dot(&self, path: &str) {
        use std::fmt::Write;
        let mut dot = String::new();

        writeln!(&mut dot, "digraph ExecutionPlan {{").unwrap();
        writeln!(&mut dot, "    rankdir=TB;").unwrap();
        writeln!(&mut dot, "    node [fontname=\"Helvetica\"];").unwrap();

        for node in &self.nodes {
            let label = format!(
                "Node {}\\n{}",
                node.id.0, parse_operation(&node.operation)
            );

            writeln!(
                &mut dot,
                "    node_{} [shape=box, style=filled, fillcolor=lightblue, label=\"{}\"];",
                node.id.0,
                label
            ).unwrap();
        }

        for buffer in self.buffers.values() {
            let label = format!(
                "Buffer {}",
                buffer.id.0,
            );

            writeln!(
                &mut dot,
                "    buffer_{} [shape=ellipse, style=filled, fillcolor=lightyellow, label=\"{}\"];",
                buffer.id.0,
                label
            ).unwrap();
        }

        for node in &self.nodes {
            for buffer in &node.input_buffers {
                writeln!(
                    &mut dot,
                    "    buffer_{} -> node_{};",
                    buffer.0,
                    node.id.0
                ).unwrap();
            }
            writeln!(
                &mut dot,
                "    node_{} -> buffer_{};",
                node.id.0,
                node.output_buffer.0
            ).unwrap();
        }

        writeln!(&mut dot, "}}").unwrap();

        std::fs::write(path, dot).expect("Failed to write execution plan");
        tracing::info!("Wrote execution plan dot to {}", path);
    }
}

fn parse_operation(operation: &DiscreteOperation) -> String {
    match operation {
        DiscreteOperation::Interpolate {..} => "Interpolate".to_string(),
        _ => format!("{:?}", operation)
    }
}