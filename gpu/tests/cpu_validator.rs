

pub fn multiply_cpu(
    a: &[f32],
    b: &mut [f32]
) {
    for i in 0..a.len() {
        b[i] *= a[i];
    }
}

pub fn multiple_parameter_cpu(
    a_arr: &[f32],
    b_arr: &mut [f32],
    a: f32,
    b: f32,
    d: f32,
    c: f32,
) {
    for i in 0..a_arr.len() {
        b_arr[i] *= a_arr[i] * a * (b + c) * d;
    }
}

pub fn multiple_globals_cpu(
    a_arr: &[f32],
    b_arr: &mut [f32],
    a: &mut f32,
    b: &mut f32,
    d: &mut f32,
    c: &mut f32,
) {
    *a = *b * *c;
    *b = *a - *d;
    *d = *c + *d;
    *c -= *d;

    for i in 0..a_arr.len() {
        b_arr[i] *= a_arr[i];
    }
}