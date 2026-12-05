use nalgebra::SMatrix;

use crate::{backend::Backend, solver::preconditioner::Preconditioner};



pub struct JacobiPreconditioner {

}

impl<B: Backend, const TD: usize> Preconditioner<B, SMatrix<f32, TD, 1>, TD> for JacobiPreconditioner {
    type State = B::Storage<f32>;
    
    fn prepare(
        &self,
        backend: &B,
        matrix: &crate::fv_implicit::BlockEllMatrix<B, TD>,
    ) -> anyhow::Result<Self::State> {
        let mut values = backend.allocate::<f32>(matrix.num_cells);
        backend.fill(&mut values, 1.0);
        backend.divide_assign_elementwise(&mut values, &matrix.values);
        Ok(values)
    }

    fn apply(
        &self,
        backend: &B,
        state: &Self::State,
        residual: &B::Storage<SMatrix<f32, TD, 1>>,
        output: &mut B::Storage<SMatrix<f32, TD, 1>>,
    ) -> anyhow::Result<()> {
        backend.mul_elementwise(&residual, state, output);
        Ok(())
    }
    
    fn new() -> Self {
        Self {

        }
    }
}