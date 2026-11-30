use anyhow::Result;
use crate::{discretization::{discrete_plan::{DiscreteOp, DiscretePlan, DiscreteTy}, discrete_plan_builder::DiscretePlanBuilder, storage_layout::StorageLayout}, execution_plan::Node, math_planner::{execution_plan::{ExecutionPlan, PlannedNode}, math_plan::{MathOp, MathTy}}, maths::datatypes::ValueType};


pub mod storage_layout;
pub mod discrete_plan;
mod discrete_plan_builder;

pub mod staggered_grid;

pub trait Discretization: NumericalLowering + StorageLayoutGeneration {
    fn discretize(
        &self,
        execution_plan: &ExecutionPlan
    ) -> anyhow::Result<DiscretePlan>;
}

pub trait NumericalLowering {
    fn represent_input(
        &self,
        math_ty: &MathTy,
    ) -> Result<DiscreteTy>;

    fn lower(
        &self,
        node: &Node<DiscreteOp>,
        inputs: &[DiscreteTy],
        output_type: &MathTy,
    ) -> Result<Option<DiscreteTy>>;
}

pub trait StorageLayoutGeneration {
    fn generate_storage_layout(
        &self,
        discrete_plan: &DiscretePlan,
    ) -> StorageLayout;
}