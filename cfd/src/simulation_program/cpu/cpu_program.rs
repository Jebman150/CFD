use crate::{SimulationSettings, discretization::{discrete_plan::{DiscreteNode, DiscreteOperation, DiscretePlan}, storage_layout::StorageLayout}, execution_planner::execution_plan::{ExecutionPlan, Operation}, simulation_program::cpu::{cpu_execution_context::CPUExecutionContext, cpu_program::kernels::{binary_element_wise::{BinaryOp, ElementwiseBinaryKernel}, differential_operator::DifferentialOperator, interpolation::InterpolationKernel, laplacian::LaplacianKernel, linear_solver::conjugate_gradient::ConjugateGradient, products::{DotProduct, MatrixVector}, time_integrator::ForwardEuler, unary_element_wise::{ElementwiseUnaryKernel, UnaryOp}}}};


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
    pub fn compile(storage_layout: &StorageLayout, discrete_plan: &DiscretePlan, execution_plan: &ExecutionPlan, settings: &SimulationSettings) -> Self {
        let compiler = CPUProgramCompiler::new(storage_layout, discrete_plan, execution_plan, settings);
        Self {
            operations: compiler.compile_operations()
        }
    }
}

struct CPUProgramCompiler<'a> {
    storage_layout: &'a StorageLayout,
    discrete_plan: &'a DiscretePlan,
    execution_plan: &'a ExecutionPlan,
    settings: &'a SimulationSettings,

    dx: f32,
    dy: f32,

    nx: usize,
    ny: usize,
}

impl<'a> CPUProgramCompiler<'a> {
    pub fn new(storage_layout: &'a StorageLayout, discrete_plan: &'a DiscretePlan, execution_plan: &'a ExecutionPlan, settings: &'a SimulationSettings) -> Self {
        let grid = &settings.grid;
        let domain = &settings.domain;

        let dx = domain.get_x_range() / grid.nx as f32;
        let dy = domain.get_y_range() / grid.ny as f32;

        Self {
            storage_layout,
            discrete_plan,
            execution_plan,
            settings,

            dx,
            dy,

            nx: grid.nx,
            ny: grid.ny,
        }
    }

    pub fn compile_operations(&self) -> Vec<Box<dyn CPUKernel>> {
        self.discrete_plan.nodes.iter()
            .map(|n| self.compile_node(n))
            .collect()
    } 

    fn compile_node(&self, node: &DiscreteNode) -> Box<dyn CPUKernel> {
        match &node.operation {
            DiscreteOperation::Divergence => Box::new(DifferentialOperator::new(self.dx, self.dy, self.nx, self.ny, &node.input_buffers, node.output_buffer, Operation::Divergence.get_derivative_scheme())),
            DiscreteOperation::Laplacian => Box::new(LaplacianKernel::new(self.dx, self.dy, self.nx, self.ny, &node.input_buffers, node.output_buffer)),
            DiscreteOperation::Gradient => Box::new(DifferentialOperator::new(self.dx, self.dy, self.nx, self.ny, &node.input_buffers, node.output_buffer, Operation::Gradient.get_derivative_scheme())),
            DiscreteOperation::SolvePDE(operator_node) => Box::new(ConjugateGradient::new(self.dx, self.dy, &node.input_buffers, node.output_buffer, operator_node)),
            DiscreteOperation::TimeIntegrator(..) => Box::new(ForwardEuler::new(0.001, &node.input_buffers, node.output_buffer)),
            DiscreteOperation::Interpolate {..} => Box::new(InterpolationKernel::new(&node.input_buffers, node.output_buffer)),
            DiscreteOperation::Add => Box::new(ElementwiseBinaryKernel::new(&node.input_buffers, node.output_buffer, BinaryOp::Add)),
            DiscreteOperation::Sub => Box::new(ElementwiseBinaryKernel::new(&node.input_buffers, node.output_buffer, BinaryOp::Sub)),
            DiscreteOperation::Mul => self.get_mul_kernel(node),
            DiscreteOperation::Scale(f) => Box::new(ElementwiseUnaryKernel::new(&node.input_buffers, node.output_buffer, UnaryOp::Scale(*f))),
            DiscreteOperation::Neg => Box::new(ElementwiseUnaryKernel::new(&node.input_buffers, node.output_buffer, UnaryOp::Neg)),
            DiscreteOperation::Assign => Box::new(ElementwiseUnaryKernel::new(&node.input_buffers, node.output_buffer, UnaryOp::Identity)),
                        
        }
    }

    fn get_mul_kernel(&self, node: &DiscreteNode) -> Box<dyn CPUKernel> {
        let input_a = self.discrete_plan.buffers.get(&node.input_buffers[0]).unwrap();
        let input_b = self.discrete_plan.buffers.get(&node.input_buffers[1]).unwrap();

        match (input_a.representation.components.len(), input_b.representation.components.len()) {
            (2, 2) => Box::new(DotProduct::new(&node.input_buffers, node.output_buffer)),
            (4, 2) => Box::new(MatrixVector::new(&node.input_buffers, node.output_buffer)),
            _ => panic!()
        }
    }
}