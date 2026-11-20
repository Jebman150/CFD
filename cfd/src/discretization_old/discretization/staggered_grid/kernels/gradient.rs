use crate::{execution_planner::execution_plan::BufferID, simulation_program::cpu::{cpu_execution_context::{CPUExecutionContext, FieldData}, cpu_program::CPUKernel}};

pub struct StaggeredGradientKernel {
    dx: f32,
    dy: f32,

    nx: usize,
    ny: usize,

    input: BufferID,
    output: BufferID,
}

impl StaggeredGradientKernel {
    pub fn new(dx: f32, dy: f32, nx: usize, ny: usize, inputs: &[BufferID], output: BufferID) -> Self {
        Self {
            dx,
            dy,
            nx,
            ny,
            input: *inputs.get(0).expect("Expected input for divergence kernel!"),
            output: output,
        }
    }
}

impl CPUKernel for StaggeredGradientKernel {
    fn execute(
        &self,
        context: &mut CPUExecutionContext
    )-> anyhow::Result<()> {
        println!("Executing divergence kernel");

        let FieldData::Scalar(scalar_field) = context.get_buffer_ref(&self.input).clone() else {
            panic!("Expected scalar field for input data in gradient kernel!");
        };
        let FieldData::Vector([out_x, out_y]) = context.get_buffer_mut(&self.output) else {
            panic!("Expected vector field for output data in gradient kernel!");
        };

        for i in 0..out_x.len() {
            let face_x = i % (self.nx + 1);
            let face_y = i / (self.nx + 1);

            let left_cell_x = face_x.saturating_sub(1);
            let left_cell_y = face_y;

            let left_cell_idx = left_cell_y * self.nx + left_cell_x;

            let right_cell_x = (face_x + 1).min(self.nx - 1);
            let right_cell_y = face_y;

            let right_cell_idx = right_cell_y * self.nx + right_cell_x;

            out_x[i] = (scalar_field[left_cell_idx] - scalar_field[right_cell_idx]) / self.dx;
        }

        for i in 0..out_y.len() {
            let face_x = i % self.nx;
            let face_y = i / self.nx;

            let top_cell_x = face_x;
            let top_cell_y = face_y.saturating_sub(1);

            let top_cell_idx = top_cell_y * self.nx + top_cell_x;

            let bottom_cell_x = face_x;
            let bottom_cell_y = (face_y + 1).min(self.ny - 1);

            let bottom_cell_idx = bottom_cell_y * self.nx + bottom_cell_x;

            out_y[i] = (scalar_field[top_cell_idx] - scalar_field[bottom_cell_idx]) / self.dy;
        }

        Ok(())
    }
}