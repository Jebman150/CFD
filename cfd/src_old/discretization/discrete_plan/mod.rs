use std::{sync::{Arc, atomic::{AtomicU64, Ordering}}};

use crate::{execution_plan::ExecutionPlan, global_id, math_planner::{execution_plan::{NodeID, Operation}, math_plan::MathOp}, maths::{datatypes::{FieldID, ValueType}, operators::OperatorNode}};

global_id!(DofSpaceID);
global_id!(BufferID);

pub type DiscretePlan = ExecutionPlan<DiscreteOp, DiscreteTy>;


#[derive(Debug)]
pub struct DiscreteBuffer {
    pub id: BufferID,
    pub producer: NodeID,
    pub is_persistent: bool,
    pub representation: DiscreteTy,
}

#[derive(Debug, Clone)]
pub struct DiscreteTy {
    pub components: Vec<DofSpaceID>,
}

impl DiscreteTy {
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
pub enum DiscreteOp {
    Divergence,
    Laplacian,
    Gradient,

    SolvePDE(Arc<OperatorNode>),
    TimeIntegrator,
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

impl Into<DiscreteOp> for &MathOp {
    fn into(self) -> DiscreteOp {
        match self {
            MathOp::Divergence => DiscreteOp::Divergence,
            MathOp::Laplacian => DiscreteOp::Laplacian,
            MathOp::Gradient => DiscreteOp::Gradient,
            MathOp::SolvePDE(operator_node) => DiscreteOp::SolvePDE(operator_node.clone()),
            MathOp::TimeIntegrator => DiscreteOp::TimeIntegrator,
            MathOp::Add => DiscreteOp::Add,
            MathOp::Sub => DiscreteOp::Sub,
            MathOp::Mul => DiscreteOp::Mul,
            MathOp::Scale(f) => DiscreteOp::Scale(f),
            MathOp::Neg => DiscreteOp::Neg,
            MathOp::Assign => DiscreteOp::Assign,
        }
    }
}