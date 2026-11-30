use std::sync::Arc;

use crate::{discretization::discrete_plan::{BufferID, DiscreteOperation, DofSpaceID}, math_planner::execution_plan::NodeID, logging::Dottable, maths::{datatypes::FieldID, operators::OperatorNode}};



pub struct OptimizedPlan {
    pub nodes: Vec<FusedNode>,
    pub active_buffers: Vec<BufferID>,
}

pub struct FusedNode {
    pub id: NodeID,
    pub operation: FusedOperation,
    pub input_buffers: Vec<BufferID>,
    pub output_buffer: BufferID,
}

#[derive(Debug)]
pub enum FusedOperation {
    Stencil {
        operator: StencilOperation,
        input: ElementwiseExpr,
    },

    SolvePDE(Arc<OperatorNode>),
    TimeIntegrator(FieldID),
    Assign,

    FusedElementwise(ElementwiseExpr),
}

#[derive(Debug)]
pub enum StencilOperation {
    Gradient,
    Laplacian,
    Divergence
}

impl FusedOperation {
    pub fn transform_non_fusable(other: &DiscreteOperation) -> Option<Self> {
        match other {
            DiscreteOperation::SolvePDE(operator_node) => Some(Self::SolvePDE(operator_node.clone())),
            DiscreteOperation::TimeIntegrator(field_id) => Some(Self::TimeIntegrator(*field_id)),
            DiscreteOperation::Assign => Some(Self::Assign),
            _ => None
        }
    }
}

#[derive(Debug)]
pub enum ElementwiseExpr {
    Input(BufferID),

    Add(Box<Self>, Box<Self>),
    Sub(Box<Self>, Box<Self>),
    Mul(Box<Self>, Box<Self>),

    Scale(Box<Self>, f32),
    Neg(Box<Self>),

    Interpolate {
        input: Box<Self>,
        target_space: Vec<(usize, DofSpaceID)>,
    },
}

impl Dottable for OptimizedPlan {
    fn to_dot(&self, path: &str) {
        use std::fmt::Write;
        let mut dot = String::new();

        writeln!(&mut dot, "digraph ExecutionPlan {{").unwrap();
        writeln!(&mut dot, "    rankdir=TB;").unwrap();
        writeln!(&mut dot, "    node [fontname=\"Helvetica\"];").unwrap();

        for node in &self.nodes {
            let label = format!(
                "Node {}\\n{:?}",
                node.id.0, node.operation
            );

            writeln!(
                &mut dot,
                "    node_{} [shape=box, style=filled, fillcolor=lightblue, label=\"{}\"];",
                node.id.0,
                label
            ).unwrap();
        }

        for buffer in self.active_buffers.iter() {
            let label = format!(
                "Buffer {}",
                buffer.0,
            );

            writeln!(
                &mut dot,
                "    buffer_{} [shape=ellipse, style=filled, fillcolor=lightyellow, label=\"{}\"];",
                buffer.0,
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