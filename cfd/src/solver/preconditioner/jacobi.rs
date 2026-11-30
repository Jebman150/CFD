use nalgebra::SMatrix;

use crate::{backend::Backend, solver::preconditioner::Preconditioner};



pub struct JacobiPreconditioner {

}

impl<B: Backend> Preconditioner<B, SMatrix<f32, 1, 1>> for JacobiPreconditioner {
    type State = B::Storage<f32>;
    
    fn prepare(
        &self,
        backend: &B,
        matrix: &crate::fv_implicit::FvMatrix<B>,
    ) -> anyhow::Result<Self::State> {
        let mut values = backend.allocate::<f32>(backend.get_size(&matrix.diagonal));
        backend.fill(&mut values, 1.0);
        backend.divide_assign_elementwise(&mut values, &matrix.diagonal);
        Ok(values)
    }

    fn apply(
        &self,
        backend: &B,
        state: &Self::State,
        residual: &B::Storage<SMatrix<f32, 1, 1>>,
        output: &mut B::Storage<SMatrix<f32, 1, 1>>,
    ) -> anyhow::Result<()> {
        backend.mul_elementwise(&residual, state, output);
        Ok(())
    }
    
    fn new() -> Self {
        Self {

        }
    }
}