use crate::{execution_planner::execution_plan::BufferID, simulation_program::cpu::{cpu_execution_context::{CPUExecutionContext, FieldData}, cpu_program::CPUKernel}};

pub struct StaggeredDivergenceKernel {
    dx: f32,
    dy: f32,

    nx: usize,

    input: BufferID,
    output: BufferID,
}

impl StaggeredDivergenceKernel {
    pub fn new(dx: f32, dy: f32, nx: usize, inputs: &[BufferID], output: BufferID) -> Self {
        Self {
            dx,
            dy,
            nx,
            input: *inputs.get(0).expect("Expected input for divergence kernel!"),
            output: output,
        }
    }
}

impl CPUKernel for StaggeredDivergenceKernel {
    fn execute(
        &self,
        context: &mut CPUExecutionContext
    )-> anyhow::Result<()> {
        println!("Executing divergence kernel");

        let FieldData::Vector([x, y]) = context.get_buffer_ref(&self.input).clone() else {
            panic!("Expected vector field for input data in divergence kernel!");
        };
        let FieldData::Scalar(output) = context.get_buffer_mut(&self.output) else {
            panic!("Expected scalar field for output data in divergence kernel!");
        };

        for i in 0..output.len() {
            let cell_x = i % self.nx;
            let cell_y = i / self.nx;

            let mut sum = 0.0f32;

            let left_x = x[cell_y * (self.nx + 1) + cell_x];
            let right_x = x[cell_y * (self.nx + 1) + cell_x + 1];

            sum += (right_x - left_x) / self.dx;

            let top_y = y[cell_y * self.nx + cell_x];
            let bottom_y = y[(cell_y + 1) * self.nx + cell_x];

            sum += (bottom_y - top_y) / self.dy;

            output[i] = sum;
        }

        Ok(())
    }
}