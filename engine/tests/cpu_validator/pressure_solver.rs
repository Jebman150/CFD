
pub fn compute_residual(
    p: &[f32],
    div: &[f32],
    nx: usize,
    ny: usize,
    dx: f32,
    dy: f32,
    dt: f32,
    density: f32
) -> Vec<f32> {
    let mut residual = vec![0.0; nx * ny];

    for y in 1..ny - 1 {
        for x in 1..nx - 1 {
            let i = y * nx + x;

            let laplacian =
                (p[i - 1] - 2.0 * p[i] + p[i + 1]) / (dx * dx)
                + (p[i - nx] - 2.0 * p[i] + p[i + nx]) / (dy * dy);

            residual[i] = density / dt * div[i] + laplacian;
        }
    }

    residual
}