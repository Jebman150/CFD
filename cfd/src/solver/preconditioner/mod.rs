use crate::{backend::Backend, fv_implicit::FvMatrix};



pub mod jacobi;

pub trait Preconditioner<B: Backend, T> {
    type State;

    fn new() -> Self;

    fn prepare(
        &self,
        backend: &B,
        matrix: &FvMatrix<B>,
    ) -> anyhow::Result<Self::State>;

    fn apply(
        &self,
        backend: &B,
        state: &Self::State,
        residual: &B::Storage<T>,
        output: &mut B::Storage<T>,
    ) -> anyhow::Result<()>;
}