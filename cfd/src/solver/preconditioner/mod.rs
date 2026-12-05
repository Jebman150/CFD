use crate::{BlockEllMatrix, backend::Backend};



pub mod jacobi;

pub trait Preconditioner<B: Backend, T, const TD: usize> {
    type State;

    fn new() -> Self;

    fn prepare(
        &self,
        backend: &B,
        matrix: &BlockEllMatrix<B, TD>,
    ) -> anyhow::Result<Self::State>;

    fn apply(
        &self,
        backend: &B,
        state: &Self::State,
        residual: &B::Storage<T>,
        output: &mut B::Storage<T>,
    ) -> anyhow::Result<()>;
}