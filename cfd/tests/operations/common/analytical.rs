use nalgebra::SVector;
#[allow(unused)]


pub fn cell(i: i32, size: usize) -> f32 {
    (i as f32 + 0.5) / size as f32
}

pub fn face(i: usize, size: usize) -> f32 {
    (i as f32) / (size as f32)
}

pub fn linear_1d(x: f32) -> f32 {
    2.0 * x + 3.0
}

pub fn linear_1d_gradient() -> f32 {
    2.0
}

pub fn quadratic_1d(x: f32) -> f32 {
    x * x
}

pub fn quadratic_1d_gradient(x: f32) -> f32 {
    2.0 * x
}

pub fn quadratic_1d_laplacian() -> f32 {
    2.0
}

pub fn linear_2d(x: f32, y: f32) -> f32 {
    2.0 * x + 3.0 * y + 1.0
}

pub fn linear_2d_gradient() -> nalgebra::SVector<f32, 2> {
    SVector::<f32, 2>::new(2.0, 3.0)
}

pub fn quadratic_2d(x: f32, y: f32) -> f32 {
    x * x + y * y
}

pub fn quadratic_2d_gradient(x: f32, y: f32) -> nalgebra::SVector<f32, 2> {
    SVector::<f32, 2>::new(2.0 * x, 2.0 * y)
}

pub fn quadratic_2d_laplacian() -> f32 {
    4.0
}