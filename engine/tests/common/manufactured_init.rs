use std::f32::consts::PI;



pub fn generate_sin_pressure_field(
    size: [usize; 2],
    dx: f32,
    dy: f32,
) -> Vec<f32> {
    let nx = size[0];
    let ny = size[1];
    let mut p = vec![0.0; nx * ny];

    for y in 1..ny - 1 {
        for x in 1..nx - 1 {
            let i = y * nx + x;

            let domain_x = x as f32* dx;
            let domain_y = y as f32* dy;

            p[i] = (PI*domain_x).sin() * (PI*domain_y).sin();
        }
    }

    p
}

pub fn manufactured_rhs(
    p: &[f32],
    size: [usize; 2],
    dx: f32,
    dy: f32,
) -> Vec<f32> {
    let nx = size[0];
    let ny = size[1];
    let mut rhs = vec![0.0; nx * ny];

    for y in 1..ny - 1 {
        for x in 1..nx - 1 {
            let i = y * nx + x;

            rhs[i] = -(
                (p[i - 1] - 2.0 * p[i] + p[i + 1]) / (dx * dx)
                + (p[i - nx] - 2.0 * p[i] + p[i + nx]) / (dy * dy)
            );
        }
    }

    rhs
}