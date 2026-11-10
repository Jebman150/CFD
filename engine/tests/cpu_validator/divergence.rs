pub fn divergence_cpu(
    u: &[f32],
    v: &[f32],
    size: [usize; 2],
    dx: f32,
    dy: f32,
) -> Vec<f32> {
    let [nx, ny] = size;

    let mut result = vec![0.0; nx * ny];

    for j in 0..ny {
        for i in 0..nx {
            let u_left = u[j * (nx + 1) + i];
            let u_right = u[j * (nx + 1) + i + 1];

            let v_bottom = v[j * nx + i];
            let v_top = v[(j + 1) * nx + i];

            result[j * nx + i] =
                (u_right - u_left) / dx
                + (v_top - v_bottom) / dy;
        }
    }

    result
}