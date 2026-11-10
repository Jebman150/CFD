pub fn vector_magnitude_cpu(
    input_x: &[f32],
    input_y: &[f32],
    grid_size: [usize; 2],
) -> Vec<f32> {
    let nx = grid_size[0];
    let ny = grid_size[1];

    let element_num = nx * ny;

    let mut result = vec![0.0; element_num];
    for i in 0..element_num {
        let x = i % nx;
        let y = i / nx;

        let left_x = y * (nx + 1) + x;
        let right_x = left_x + 1;

        let bottom_y = y * nx + x;
        let top_y = bottom_y + nx;

        let val_x = 0.5 * (input_x[left_x] + input_x[right_x]);
        let val_y = 0.5 * (input_y[bottom_y] + input_y[top_y]);

        result[i] = val_x.abs() + val_y.abs();
    }
    result
}