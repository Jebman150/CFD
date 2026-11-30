use std::marker::PhantomData;

use anyhow::Ok;
use nalgebra::SMatrix;

use crate::{LinearSolver, backend::Backend, fv_implicit::FvMatrix, solver::{PreconditionedLinearSolver, SolverConfig, preconditioner::Preconditioner}};



pub struct PCG<B: Backend, P: Preconditioner<B, SMatrix<f32, 1, 1>>> {
    pub config: SolverConfig,
    pub preconditioner: P,
    precon_state: Option<P::State>,
    _marker: PhantomData<B>
}

impl<B: Backend, P: Preconditioner<B, SMatrix<f32, 1, 1>>> PCG<B, P> {
    pub fn new(config: SolverConfig) -> Self {
        Self {
            config,
            preconditioner: P::new(),
            precon_state: None,
            _marker: PhantomData
        }
    }
}

impl<B: Backend, P: Preconditioner<B, SMatrix<f32, 1, 1>>> PreconditionedLinearSolver<B, SMatrix<f32, 1, 1>, P> for PCG<B, P> {
    fn prepare_precon(&mut self, backend: &B, matrix: &FvMatrix<B>) -> anyhow::Result<()> {
        self.precon_state = Some(self.preconditioner.prepare(backend, matrix)?);
        Ok(())
    }
}

impl<B: Backend, P: Preconditioner<B, SMatrix<f32, 1, 1>>> LinearSolver<B, SMatrix<f32, 1, 1>> for PCG<B, P> {
    fn solve<const D: usize>(
        &self,
        backend: &B,
        mesh: &crate::Mesh<D>,
        matrix: &crate::fv_implicit::FvMatrix<B>,
        x: &mut <B as crate::backend::Backend>::Storage<SMatrix<f32, 1, 1>>,
    ) -> anyhow::Result<super::SolveReport> {
        let Some(prec_state) = &self.precon_state else {
            anyhow::bail!("PCG failure: Preconditioner not prepared for matrix!");
        };

        let mut r = backend.allocate_like(&matrix.source);
        let mut z = backend.allocate_like(&matrix.source);
        let mut p = backend.allocate_like(&matrix.source);
        let mut ap = backend.allocate_like(&matrix.source);

        // let mut rr = backend.allocate_var::<f32>();
        // let mut pap = backend.allocate_var::<f32>();
        // let mut alpha = backend.allocate_var::<f32>();
        // let mut beta = backend.allocate_var::<f32>();

        backend.matvec(mesh, matrix, x, &mut ap)?;
        backend.copy(&matrix.source, &mut r);
        backend.axpy(&mut r, &ap, &-1.0);
        self.preconditioner.apply(backend, prec_state, &r, &mut z)?;

        backend.copy(&z, &mut p);

        let mut rz = backend.dot(&r, &z)?.to_scalar();
        let rr = backend.dot(&r, &r)?.to_scalar();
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
            backend.matvec(mesh, matrix, &p, &mut ap)?;
            let pap = backend.dot(&p, &ap)?.to_scalar();

            anyhow::ensure!(
                pap.is_finite() && pap > 0.0,
                "CG breakdown: p^T A p must be positive and finite, got {}",
                pap
            );

            let alpha = rz / pap;

            backend.axpy(x, &p, &alpha);
            backend.axpy(&mut r, &ap, &-alpha);

            self.preconditioner.apply(backend, prec_state, &r, &mut z)?;

            let rz_new = backend.dot(&r, &z)?.to_scalar();

            final_residual = backend.dot(&r, &r)?.to_scalar().sqrt();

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