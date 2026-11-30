use anyhow::Ok;
use nalgebra::SMatrix;

use crate::{backend::Backend, solver::{LinearSolver, SolverConfig}};



pub struct ConjugateGradient {
    pub config: SolverConfig
}

impl ConjugateGradient {
    pub fn new(config: SolverConfig) -> Self {
        Self {
            config
        }
    }
}

impl<B: Backend> LinearSolver<B, SMatrix<f32, 1, 1>> for ConjugateGradient {
    fn solve<const D: usize>(
        &self,
        backend: &B,
        mesh: &crate::Mesh<D>,
        matrix: &crate::fv_implicit::FvMatrix<B>,
        x: &mut <B as crate::backend::Backend>::Storage<SMatrix<f32, 1, 1>>,
    ) -> anyhow::Result<super::SolveReport> {
        let mut r = backend.allocate_like(&matrix.source);
        let mut p = backend.allocate_like(&matrix.source);
        let mut ap = backend.allocate_like(&matrix.source);

        // let mut rr = backend.allocate_var::<f32>();
        // let mut pap = backend.allocate_var::<f32>();
        // let mut alpha = backend.allocate_var::<f32>();
        // let mut beta = backend.allocate_var::<f32>();

        backend.matvec(mesh, matrix, x, &mut ap)?;
        backend.copy(&matrix.source, &mut r);
        backend.axpy(&mut r, &ap, &-1.0);

        backend.copy(&r, &mut p);

        let mut rr = backend.dot(&r, &r)?.to_scalar();
        let initial_residual = rr.sqrt();
        let mut final_residual = f32::MAX;

        if initial_residual < self.config.absolute_tolerance {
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

            let alpha = rr / pap;

            backend.axpy(x, &p, &alpha);
            backend.axpy(&mut r, &ap, &-alpha);

            let rr_new = backend.dot(&r, &r)?.to_scalar();
            final_residual = rr_new.sqrt();

            anyhow::ensure!(
                final_residual.is_finite(),
                "CG breakdown: residual is not finite"
            );

            if final_residual < self.config.absolute_tolerance {
                return Ok(super::SolveReport {
                    iterations: i + 1,
                    initial_residual,
                    final_residual,
                    converged: true
                })
            }

            let beta = rr_new / rr;
            backend.xpay(&mut p, &r, &beta);
            rr = rr_new;
        }

        return Ok(super::SolveReport {
            iterations: self.config.max_iterations,
            initial_residual: initial_residual,
            final_residual,
            converged: false
        })
    }
}