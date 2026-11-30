use crate::{Boundary, maths::boundary_conditions::BoundaryConditionDef};



pub mod conjugate_gradient;

struct Stencil {
    values: [[f32; 3]; 3],
}

impl Stencil {

    pub fn identity() -> Self {
        Self {
            values: [
                [ 0.0,  0.0,  0.0],
                [ 0.0,  1.0,  0.0],
                [ 0.0,  0.0,  0.0]
            ]
        }
    }

    pub fn laplacian(dx: f32, dy: f32) -> Self {
        let dx2 = dx * dx;
        let dy2 = dy * dy;

        Self {
            values: [
                [0.0, 1.0 / dy2, 0.0],
                [1.0 / dx2, -2.0 / dx2 - 2.0 / dy2, 1.0 / dx2],
                [0.0, 1.0 / dy2, 0.0],
            ],
        }
    }
}


struct LinearOperator {
    stencil: Stencil,
    dx: f32,
    dy: f32
}

impl LinearOperator {
    fn apply(
        &self,
        input: &[f32],
        output: &mut [f32],
        nx: usize,
        ny: usize,
        boundary_conditions: Option<&Box<dyn BoundaryConditionDef>>,
    ) {
        assert!(nx > 0 && ny > 0);
        assert_eq!(input.len(), nx * ny);
        assert_eq!(output.len(), nx * ny);

        for y in 0..ny {
            for x in 0..nx {
                let i = y * nx + x;

                let mut sum = 0.0;

                for sy in 0..3 {
                    for sx in 0..3 {
                        let coefficient = self.stencil.values[sy][sx];

                        if coefficient == 0.0 {
                            continue;
                        }

                        let neighbor_x = x as isize + sx as isize - 1;
                        let neighbor_y = y as isize + sy as isize - 1;

                        let value = self.get_value(
                            input,
                            neighbor_x,
                            neighbor_y,
                            nx,
                            ny,
                            self.dx,
                            self.dy,
                            boundary_conditions,
                        );

                        sum += coefficient * value;
                    }
                }

                output[i] = sum;
            }
        }
    }

    fn get_value(
        &self,
        input: &[f32],
        x: isize,
        y: isize,
        nx: usize,
        ny: usize,
        dx: f32,
        dy: f32,
        boundary_conditions: Option<&Box<dyn BoundaryConditionDef>>,
    ) -> f32 {
        if x >= 0 && x < nx as isize &&
        y >= 0 && y < ny as isize {
            return input[y as usize * nx + x as usize];
        }

        if x < 0 {
            let interior = input[y as usize * nx];

            return boundary_conditions.unwrap().get_ghost_value(
                interior,
                0.0,
                (y as f32 + 0.5) * dy,
                dx,
                0,
                Boundary::Left,
            );
        }

        if x >= nx as isize {
            let interior = input[y as usize * nx + nx - 1];

            return boundary_conditions.unwrap().get_ghost_value(
                interior,
                nx as f32 * dx,
                (y as f32 + 0.5) * dy,
                dx,
                0,
                Boundary::Right,
            );
        }

        if y < 0 {
            let interior = input[x as usize];

            return boundary_conditions.unwrap().get_ghost_value(
                interior,
                (x as f32 + 0.5) * dx,
                0.0,
                dy,
                0,
                Boundary::Bottom,
            );
        }

        if y >= ny as isize {
            let interior = input[(ny - 1) * nx + x as usize];

            return boundary_conditions.unwrap().get_ghost_value(
                interior,
                (x as f32 + 0.5) * dx,
                ny as f32 * dy,
                dy,
                0,
                Boundary::Top,
            );
        }

        unreachable!()
    }
}

