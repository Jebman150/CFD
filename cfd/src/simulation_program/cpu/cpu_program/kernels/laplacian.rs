use crate::{Boundary, execution_planner::execution_plan::BufferID, maths::boundary_conditions::BoundaryConditionDef, simulation_program::cpu::{cpu_execution_context::{CPUExecutionContext, FieldData}, cpu_program::CPUKernel}};



pub struct LaplacianKernel {
    dx: f32,
    dy: f32,

    nx: usize,
    ny: usize,

    input: BufferID,
    output: BufferID,
}

impl LaplacianKernel {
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

    fn sample(&self, field: &FieldData, component: usize, x: isize, y: isize, boundary_conditions: Option<&Box<dyn BoundaryConditionDef>>) -> f32 {
        let dimensions = field.dimensions[component];

        if x >= 0 && y >= 0 {
            let x = x as usize;
            let y = y as usize;
            if x < dimensions[0] && y < dimensions[1] {
                let idx = y * dimensions[0] + x;
                return field.components[component][idx];
            }

            if x >= dimensions[0] && y >= dimensions[1] {
                tracing::info!("Encountered too large indices [{}, {}]", x, y);
            }

            if x == dimensions[0] {
                let idx = (y + 1) * dimensions[0] - 1;
                let interior_value = field.components[component][idx];
                let (_, y_coord) = self.get_physical_coord(x as isize, y as isize, dimensions);
                return boundary_conditions.unwrap().get_ghost_value(interior_value, self.nx as f32 * self.dx, y_coord, self.dx, component, Boundary::Right);
            }

            if y == dimensions[1] {
                let idx = (dimensions[1] - 1) * dimensions[0] + x;
                let interior_value = field.components[component][idx];
                let (x_coord, _) = self.get_physical_coord(x as isize, y as isize, dimensions);
                return boundary_conditions.unwrap().get_ghost_value(interior_value, x_coord, self.ny as f32 * self.dy, self.dy, component, Boundary::Top);
            }

            tracing::error!("Invalid sampling indices: [{}, {}] for dimensions {:?}", x, y, dimensions);
            unreachable!()
        }

        if x.is_negative() && y.is_negative() {
            tracing::info!("Encountered negative indices [{}, {}]", x, y);
        }

        if x.is_negative() {
            let y = y as usize;
            let idx = y * dimensions[0];
            let interior_value = field.components[component][idx];
            let (_, y_coord) = self.get_physical_coord(x, y as isize, dimensions);
            return boundary_conditions.unwrap().get_ghost_value(interior_value, 0.0, y_coord, self.dx, component, Boundary::Left);
        }

        if y.is_negative() {
            let x = x as usize;
            let idx = x;
            let interior_value = field.components[component][idx];
            let (x_coord, _) = self.get_physical_coord(x as isize, y, dimensions);
            return boundary_conditions.unwrap().get_ghost_value(interior_value, x_coord, 0.0, self.dy, component, Boundary::Bottom);
        }

        tracing::error!("Invalid sampling indices: [{}, {}]", x, y);
        unreachable!()
    }

    fn get_physical_coord(&self, x: isize, y: isize, dim: [usize; 2]) -> (f32, f32) {
        let x_coord = if dim[0] == self.nx {
            (x as f32 + 0.5) * self.dx
        } else {
            (x as f32) * self.dx
        };
        let y_coord = if dim[1] == self.ny {
            (y as f32 + 0.5) * self.dy
        } else {
            (y as f32) * self.dy
        };
        (x_coord, y_coord)
    }
}

impl CPUKernel for LaplacianKernel {
    fn execute(
        &self,
        context: &mut CPUExecutionContext
    )-> anyhow::Result<()> {
        let input_buf = context.get_buffer_ref(&self.input).clone();
        let input_bc = context.get_boundary_conditions(&self.input).map(|c| c.clone());
        let output_buf = context.get_buffer_mut(&self.output);

        let input = &input_buf.components[0];
        let output = &mut output_buf.components[0];

        let nx = input_buf.dimensions[0][0];

        for i in 0..output.len() {
            let cell_x = i % nx;
            let cell_y = i / nx;

            let left_val = self.sample(&input_buf, 0, cell_x as isize - 1, cell_y as isize, input_bc.as_ref());
            let right_val = self.sample(&input_buf, 0, cell_x as isize + 1, cell_y as isize, input_bc.as_ref());

            let x_sum = left_val + right_val;

            let bottom_val = self.sample(&input_buf, 0, cell_x as isize, cell_y as isize - 1, input_bc.as_ref());
            let top_val = self.sample(&input_buf, 0, cell_x as isize, cell_y as isize + 1, input_bc.as_ref());

            let y_sum = top_val + bottom_val;

            let center = 2.0 * input[i];

            output[i] = (x_sum - center) / (self.dx * self.dx) + (y_sum - center) / (self.dy * self.dy);
        }

        Ok(())
    }
}