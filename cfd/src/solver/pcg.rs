use std::marker::PhantomData;

use anyhow::Ok;
use nalgebra::SMatrix;

use crate::{BlockEllMatrix, LinearSolver, backend::Backend, solver::{PreconditionedLinearSolver, SolverConfig, preconditioner::Preconditioner}};



pub struct PCG<B: Backend, const TD: usize, P: Preconditioner<B, SMatrix<f32, TD, 1>, TD>> {
    pub config: SolverConfig,
    pub preconditioner: P,
    precon_state: Option<P::State>,
    _marker: PhantomData<B>
}

impl<B: Backend, const TD: usize, P: Preconditioner<B, SMatrix<f32, TD, 1>, TD>> PCG<B, TD, P> {
    pub fn new(config: SolverConfig) -> Self {
        Self {
            config,
            preconditioner: P::new(),
            precon_state: None,
            _marker: PhantomData
        }
    }
}

impl<B: Backend, const TD: usize, P: Preconditioner<B, SMatrix<f32, TD, 1>, TD>> PreconditionedLinearSolver<B, SMatrix<f32, TD, 1>, TD, P> for PCG<B, TD, P> {
    fn prepare_precon(&mut self, backend: &B, matrix: &BlockEllMatrix<B, TD>) -> anyhow::Result<()> {
        self.precon_state = Some(self.preconditioner.prepare(backend, matrix)?);
        Ok(())
    }
}

impl<B: Backend, const TD: usize, P: Preconditioner<B, SMatrix<f32, TD, 1>, TD>> LinearSolver<B, SMatrix<f32, TD, 1>, TD> for PCG<B, TD, P> {
    fn solve(
        &self,
        backend: &B,
        matrix: &crate::fv_implicit::BlockEllMatrix<B, TD>,
        x: &mut B::Storage<SMatrix<f32, TD, 1>>,
    ) -> anyhow::Result<super::SolveReport> {
        let Some(prec_state) = &self.precon_state else {
            anyhow::bail!("PCG failure: Preconditioner not prepared for matrix!");
        };

        let mut r = backend.allocate_with_like(&matrix.source, SMatrix::zeros());
        let mut z = backend.allocate_with_like(&matrix.source, SMatrix::zeros());
        let mut p = backend.allocate_with_like(&matrix.source, SMatrix::zeros());
        let mut ap = backend.allocate_with_like(&matrix.source, SMatrix::zeros());

        // let mut rr = backend.allocate_var::<f32>();
        // let mut pap = backend.allocate_var::<f32>();
        // let mut alpha = backend.allocate_var::<f32>();
        // let mut beta = backend.allocate_var::<f32>();

        backend.matvec(matrix, x, &mut ap)?;
        backend.copy(&matrix.source, &mut r);
        backend.axpy(&mut r, &ap, &-1.0);
        self.preconditioner.apply(backend, prec_state, &r, &mut z)?;

        backend.copy(&z, &mut p);

        let mut rz = backend.dot(&r, &z)?;
        let rr = backend.dot(&r, &r)?;
        let initial_residual = rr.sqrt();
        let mut final_residual = f32::MAX;

        let tolerance = self.config.absolute_tolerance.max(self.config.relative_tolerance * initial_residual);

        if initial_residual < tolerance {
            return Ok(super::SolveReport {
                iterations: 0,
                initial_residual,
                final_residual: initial_residual,
                converged: true
            })
        }

        for i in 0..self.config.max_iterations {
            backend.matvec(matrix, &p, &mut ap)?;
            let pap = backend.dot(&p, &ap)?;

            anyhow::ensure!(
                pap.is_finite() && pap > 0.0,
                "CG breakdown: p^T A p must be positive and finite, got {}",
                pap
            );

            let alpha = rz / pap;

            backend.axpy(x, &p, &alpha);
            backend.axpy(&mut r, &ap, &-alpha);

            self.preconditioner.apply(backend, prec_state, &r, &mut z)?;

            let rz_new = backend.dot(&r, &z)?;

            final_residual = backend.dot(&r, &r)?.sqrt();

            anyhow::ensure!(
                final_residual.is_finite(),
                "CG breakdown: residual is not finite"
            );

            if final_residual < tolerance {
                return Ok(super::SolveReport {
                    iterations: i + 1,
                    initial_residual,
                    final_residual,
                    converged: true
                })
            }

            let beta = rz_new / rz;
            backend.xpay(&mut p, &z, &beta);
            rz = rz_new;
        }

        return Ok(super::SolveReport {
            iterations: self.config.max_iterations,
            initial_residual: initial_residual,
            final_residual,
            converged: false
        })
    }
}