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

impl Default for ConjugateGradient {
    fn default() -> Self {
        Self {
            config: Default::default()
        }
    }
}

impl<B: Backend, const TD: usize> LinearSolver<B, SMatrix<f32, TD, 1>, TD> for ConjugateGradient {
    fn solve(
        &self,
        backend: &B,
        matrix: &crate::fv_implicit::BlockEllMatrix<B, TD>,
        x: &mut B::Storage<SMatrix<f32, TD, 1>>,
    ) -> anyhow::Result<super::SolveReport> {
        let mut r = backend.allocate_with_like(&matrix.source, SMatrix::zeros());
        let mut p = backend.allocate_with_like(&matrix.source, SMatrix::zeros());
        let mut ap = backend.allocate_with_like(&matrix.source, SMatrix::zeros());

        // let mut rr = backend.allocate_var::<f32>();
        // let mut pap = backend.allocate_var::<f32>();
        // let mut alpha = backend.allocate_var::<f32>();
        // let mut beta = backend.allocate_var::<f32>();

        backend.matvec(matrix, x, &mut ap)?;
        backend.copy(&matrix.source, &mut r);
        backend.axpy(&mut r, &ap, &-1.0);

        backend.copy(&r, &mut p);

        let mut rr = backend.dot(&r, &r)?;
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
            backend.matvec(matrix, &p, &mut ap)?;
            let pap = backend.dot(&p, &ap)?;

            /*anyhow::ensure!(
                pap.is_finite() && pap > 0.0,
                "CG breakdown: p^T A p must be positive and finite, got {}",
                pap
            );*/

            let alpha = rr / pap;

            backend.axpy(x, &p, &alpha);
            backend.axpy(&mut r, &ap, &-alpha);

            let rr_new = backend.dot(&r, &r)?;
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