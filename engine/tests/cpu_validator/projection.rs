pub fn projection_cpu(
    p: &[f32],
    u: &[f32],
    v: &[f32],
    grid_size: [usize; 2],
    dx: f32,
    dy: f32,
    dt: f32,
    density: f32,
) -> (Vec<f32>, Vec<f32>) {
    let [nx, ny] = grid_size;

    assert_eq!(p.len(), nx * ny);
    assert_eq!(u.len(), (nx + 1) * ny);
    assert_eq!(v.len(), nx * (ny + 1));

    assert!(dx > 0.0 && dy > 0.0);
    assert!(dt > 0.0 && density > 0.0);

    let mut projected_u = u.to_vec();
    let mut projected_v = v.to_vec();

    let scale_x = dt / (density * dx);
    let scale_y = dt / (density * dy);

    // Correct horizontal velocity components.
    // Interior vertical faces only.
    for j in 0..ny {
        for i in 1..nx {
            let left = p[j * nx + i - 1];
            let right = p[j * nx + i];

            let dp_dx = right - left;

            let index = j * (nx + 1) + i;

            projected_u[index] += scale_x * dp_dx;
        }
    }

    // Correct vertical velocity components.
    // Interior horizontal faces only.
    for j in 1..ny {
        for i in 0..nx {
            let top = p[(j - 1) * nx + i];
            let bottom = p[j * nx + i];

            let dp_dy = bottom - top;

            let index = j * nx + i;

            projected_v[index] += scale_y * dp_dy;
        }
    }

    (projected_u, projected_v)
}