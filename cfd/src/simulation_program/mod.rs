pub mod cpu;

pub trait Session {
    fn execute(&mut self) -> anyhow::Result<()>;

    fn set_scalar_field(&mut self, label: &str, value: f32);
    fn set_scalar_field_func(&mut self, label: &str, func: fn(f32, f32) -> f32);

    fn set_vector_field_func(&mut self, label: &str, x_init: fn(f32, f32) -> f32, y_init: fn(f32, f32) -> f32);

    fn read_scalar_field(&self, label: &str) -> Vec<f32>;
    fn read_vector_field(&self, label: &str) -> [Vec<f32>; 2];
}