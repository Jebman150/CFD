use anyhow::Result;
use crate::{discretization::{discrete_plan::{DiscretePlan, DiscreteValue}, discrete_plan_builder::DiscretePlanBuilder, storage_layout::StorageLayout}, execution_planner::execution_plan::{ExecutionPlan, PlannedNode}, maths::datatypes::ValueType};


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
        value_type: ValueType,
    ) -> Result<DiscreteValue>;

    fn lower(
        &self,
        builder: &mut DiscretePlanBuilder,
        node: PlannedNode,
        inputs: &[DiscreteValue],
        output_type: ValueType,
    ) -> Result<Option<DiscreteValue>>;
}

pub trait StorageLayoutGeneration {
    fn generate_storage_layout(
        &self,
        discrete_plan: &DiscretePlan,
    ) -> StorageLayout;
}