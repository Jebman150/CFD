use std::collections::HashMap;

use crate::{Boundary, discretization::discrete_plan::Axis, execution_planner::execution_plan::{BufferID, DerivativeComponent}, maths::{boundary_conditions::BoundaryConditionDef, datatypes::ValueType}, simulation_program::cpu::{cpu_execution_context::{CPUExecutionContext, FieldData}, cpu_program::CPUKernel}};

pub struct DifferentialOperator {
    dx: f32,
    dy: f32,
    nx: usize,
    ny: usize,

    scheme: HashMap<ValueType, Vec<DerivativeComponent>>,

    input: BufferID,
    output: BufferID,
}

impl DifferentialOperator {
    pub fn new(dx: f32, dy: f32, nx: usize, ny: usize, inputs: &[BufferID], output: BufferID, scheme: HashMap<ValueType, Vec<DerivativeComponent>>) -> Self {
        Self {
            dx,
            dy,
            nx,
            ny,
            input: *inputs.get(0).expect("Expected input for divergence kernel!"),
            output: output,
            scheme,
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
                return boundary_conditions.unwrap().get_ghost_value(interior_value, self.nx as f32 * self.dx, y_coord, self.dx / 2.0, component, Boundary::Right);
            }

            if y == dimensions[1] {
                let idx = (dimensions[1] - 1) * dimensions[0] + x;
                let interior_value = field.components[component][idx];
                let (x_coord, _) = self.get_physical_coord(x as isize, y as isize, dimensions);
                return boundary_conditions.unwrap().get_ghost_value(interior_value, x_coord, self.ny as f32 * self.dy, self.dy / 2.0, component, Boundary::Top);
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

    fn get_derivative_indices(
        x: isize,
        y: isize,
        axis: Axis,
        source_dimensions: [usize; 2],
        target_dimensions: [usize; 2],
    ) -> ((isize, isize), (isize, isize)) {
        let axis_index = match axis {
            Axis::X => 0,
            Axis::Y => 1,
        };

        let source_size = source_dimensions[axis_index];
        let target_size = target_dimensions[axis_index];

        match source_size.cmp(&target_size) {
            std::cmp::Ordering::Greater => {
                // Source has one additional sample.
                // E.g. Face -> Cell.
                match axis {
                    Axis::X => ((x, y), (x + 1, y)),
                    Axis::Y => ((x, y), (x, y + 1)),
                }
            }

            std::cmp::Ordering::Less => {
                // Target has one additional sample.
                // E.g. Cell -> Face.
                match axis {
                    Axis::X => ((x - 1, y), (x, y)),
                    Axis::Y => ((x, y - 1), (x, y)),
                }
            }

            std::cmp::Ordering::Equal => {
                panic!("Source and target dimensions must differ along the derivative axis");
            }
        }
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

impl CPUKernel for DifferentialOperator {
    fn execute(
        &self,
        context: &mut CPUExecutionContext
    )-> anyhow::Result<()> {
        let mut input = context.get_buffer_ref(&self.input).clone();
        let input_bc = context.get_boundary_conditions(&self.input).map(|c| c.clone());
        let output = context.get_buffer_mut(&self.output);

        if input_bc.is_some() {
            for comp in 0..input.components.len() {
                if input.dimensions[comp][0] == self.nx + 1 {
                    for y in 0..input.dimensions[comp][1] {
                        let idx_left = y * input.dimensions[comp][0];
                        let (_, y_coord) = self.get_physical_coord(0, y as isize, input.dimensions[comp]);
                        input.components[comp][idx_left] = input_bc.as_ref().unwrap().get_ghost_value(
                            input.components[comp][idx_left+1],
                            0.0, y_coord,
                            self.dx, comp,
                            Boundary::Left
                        );

                        let idx_right = (y + 1) * input.dimensions[comp][0] - 1;
                        let (_, y_coord) = self.get_physical_coord(self.nx as isize, y as isize, input.dimensions[comp]);
                        input.components[comp][idx_right] = input_bc.as_ref().unwrap().get_ghost_value(
                            input.components[comp][idx_right-1],
                            self.nx as f32 * self.dx, y_coord,
                            self.dx, comp,
                            Boundary::Right
                        );
                    }
                }

                if input.dimensions[comp][1] == self.ny + 1 {
                    for x in 0..input.dimensions[comp][0] {
                        let idx_bottom = x;
                        let (x_coord, _) = self.get_physical_coord(x as isize, 0, input.dimensions[comp]);
                        input.components[comp][idx_bottom] = input_bc.as_ref().unwrap().get_ghost_value(
                            input.components[comp][idx_bottom+1],
                            x_coord, 0.0,
                            self.dy, comp,
                            Boundary::Bottom
                        );

                        let idx_top = (input.dimensions[comp][1] - 1) * input.dimensions[comp][0] + x;
                        let (x_coord, _) = self.get_physical_coord(x as isize, self.ny as isize, input.dimensions[comp]);
                        input.components[comp][idx_top] = input_bc.as_ref().unwrap().get_ghost_value(
                            input.components[comp][idx_top-1],
                            x_coord, self.ny as f32 * self.dy,
                            self.dy, comp,
                            Boundary::Top
                        );
                    }
                }
            }
        }


        let input_type = match input.components.len() {
            1 => ValueType::Scalar,
            2 => ValueType::Vector,
            4 => ValueType::Matrix,
            _ => anyhow::bail!("Input dimensions invalid!")
        };

        let Some(scheme) = self.scheme.get(&input_type) else {
            tracing::error!("No derivative scheme found for type {:?}", input_type);
            tracing::error!("Available derivative schemes for types {:?}", self.scheme.keys().collect::<Vec<&ValueType>>());
            anyhow::bail!("Could not execute differential kernel");
        };

        assert_eq!(scheme.len(), output.components.len());

        for (comp, (out_comp, out_dim)) in scheme.iter().zip(output.components.iter_mut().zip(output.dimensions.iter())) {
            for (index, out_value) in out_comp.iter_mut().enumerate() {
                let mut sum = 0.0;

                let x = index % out_dim[0];
                let y = index / out_dim[0];

                for term in comp.terms.iter() {

                    let ((x_plus_i, y_plus_i), (x_minus_i, y_minus_i)) = Self::get_derivative_indices(
                        x as isize, y as isize, 
                        term.axis, 
                        input.dimensions[term.component], 
                        *out_dim
                    );

                    let plus_i = self.sample(&input, term.component, x_plus_i , y_plus_i, input_bc.as_ref());
                    let minus_i = self.sample(&input, term.component, x_minus_i , y_minus_i, input_bc.as_ref());

                    let h = 
                    match term.axis {
                        Axis::X => self.dx,
                        Axis::Y => self.dy,
                    };

                    sum += (plus_i - minus_i) / h;
                }
                *out_value = sum;
            }
        }

        Ok(())
    }
}