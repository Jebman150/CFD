
use crate::{DiscretizationScheme, Domain, SimulationSettings, TimeIntegrator, execution_planner::{execution_graph::Operation, execution_plan::{ExecutionPlan, PlannedNode}}, simulation_program::cpu::cpu_execution_context::CPUExecutionContext};


pub mod kernels;

pub trait CPUKernel {
    fn execute(
        &self,
        context: &mut CPUExecutionContext
    ) -> anyhow::Result<()>;
}

pub struct CPUProgram {
    pub operations: Vec<Box<dyn CPUKernel>>,
}

impl CPUProgram {
    pub fn compile(plan: &ExecutionPlan, settings: &SimulationSettings) -> Self {
        Self {
            operations: plan.nodes.iter().map(|op| Self::create_kernel(op, settings)).flatten().collect()
        }
    }

    fn create_kernel(op: &PlannedNode, settings: &SimulationSettings) -> Option<Box<dyn CPUKernel>> {
        let (nx, ny) = (settings.grid.nx, settings.grid.ny);
        if DiscretizationScheme::StaggeredGrid != settings.discretization_scheme { todo!() };
        let dx = settings.domain.get_x_range() / nx as f32;
        let dy = settings.domain.get_y_range() / ny as f32;

        match op.operation {
            Operation::Divergence => Some(Box::new(kernels::divergence::StaggeredDivergenceKernel::new(dx, dy, nx, &op.input_buffers, op.output_buffer))),
            Operation::Input(..) => None,
            Operation::Laplacian => todo!(),
            Operation::Gradient => Some(Box::new(kernels::gradient::StaggeredGradientKernel::new(dx, dy, nx, ny, &op.input_buffers, op.output_buffer))),
            Operation::TimeIntegrator(field_id, value_type) => todo!(),
        }
    }
}