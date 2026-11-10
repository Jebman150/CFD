use gpu::{GPU, GPUArray, GPUScalar};

use crate::validation::comparator::Comparator;


pub trait TestCheck {
    fn check(&self, gpu: &GPU) -> anyhow::Result<()>;
}

pub struct ArrayCheck<T, C> {
    pub name: &'static str,
    pub array: GPUArray<T>,
    pub expected: Vec<T>,
    pub comparator: C
}

impl<T, C> TestCheck for ArrayCheck<T, C>
where
    C: Comparator<T>,
    T: bytemuck::Pod
{
    fn check(&self, gpu: &GPU) -> anyhow::Result<()> {
        let read_back = gpu.read_back(&self.array)?;

        self.comparator.compare(
            &self.expected,
            &read_back,
        )
        .map_err(|e| {
            anyhow::anyhow!(
                "Resource '{}' validation failed: {e}",
                self.name
            )
        })
    }
}

pub struct ScalarCheck<T, C> {
    pub name: &'static str,
    pub scalar: GPUScalar<T>,
    pub expected: T,
    pub comparator: C
}

impl<T, C> TestCheck for ScalarCheck<T, C>
where
    C: Comparator<T>,
    T: bytemuck::Pod + Default + std::fmt::Debug,
    gpu::kernel_definition::ElementType: From<T>
{
    fn check(&self, gpu: &GPU) -> anyhow::Result<()> {
        let read_back = gpu.read_back_scalar(&self.scalar)?;

        self.comparator.compare(
            &[self.expected],
            &[read_back],
        )
        .map_err(|e| {
            anyhow::anyhow!(
                "Resource '{}' validation failed: {e}",
                self.name
            )
        })
    }
}