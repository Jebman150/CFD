use anyhow::Ok;
use nalgebra::SMatrix;

use crate::{backend::Backend, solver::{LinearSolver, SolverConfig}};



pub struct BiCGSTAB {
    pub config: SolverConfig
}

impl BiCGSTAB {
    pub fn new(config: SolverConfig) -> Self {
        Self {
            config
        }
    }
}

impl<B: Backend, const TD: usize> LinearSolver<B, SMatrix<f32, TD, 1>, TD> for BiCGSTAB {
    
fn solve(
    &self,
        backend: &B,
        matrix: &crate::fv_implicit::BlockEllMatrix<B, TD>,
        x: &mut B::Storage<SMatrix<f32, TD, 1>>,
    ) -> anyhow::Result<super::SolveReport> {
        let mut r = backend.allocate_with_like(&matrix.source, SMatrix::zeros());
        let mut r_hat = backend.allocate_with_like(&matrix.source, SMatrix::zeros());

        let mut p = backend.allocate_with_like(&matrix.source, SMatrix::zeros());
        let mut v = backend.allocate_with_like(&matrix.source, SMatrix::zeros());

        let mut s = backend.allocate_with_like(&matrix.source, SMatrix::zeros());
        let mut t = backend.allocate_with_like(&matrix.source, SMatrix::zeros());

        let mut ax = backend.allocate_with_like(&matrix.source, SMatrix::zeros());

        // r = b - A*x
        backend.matvec(matrix, x, &mut ax)?;
        backend.copy(&matrix.source, &mut r);
        backend.axpy(&mut r, &ax, &-1.0);

        // Fixed shadow residual: r_hat = r
        backend.copy(&r, &mut r_hat);

        let initial_residual = backend.dot(&r, &r)?.sqrt();
        let mut final_residual = initial_residual;

        let tolerance = self.config.absolute_tolerance.max(self.config.relative_tolerance * initial_residual);

        if initial_residual < tolerance {
            return Ok(super::SolveReport {
                iterations: 0,
                initial_residual,
                final_residual: initial_residual,
                converged: true,
            });
        }

        // Initial BiCGSTAB state
        backend.copy(&r, &mut p);
        // v = 0, since p is initially r and v is only used after its first update.
        // No explicit initialization is necessary if matvec overwrites its output.

        let mut rho_old = 1.0_f32;
        let mut alpha = 1.0_f32;
        let mut omega = 1.0_f32;

        let mut rho = backend.dot(&r_hat, &r)?;

        anyhow::ensure!(
            rho.is_finite() && rho != 0.0,
            "BiCGSTAB breakdown: initial shadow residual product is zero or non-finite"
        );

        for i in 0..self.config.max_iterations {
            // rho = r_hat^T * r
            rho = backend.dot(&r_hat, &r)?;

            anyhow::ensure!(
                rho.is_finite() && rho != 0.0,
                "BiCGSTAB breakdown: shadow residual product is zero or non-finite"
            );

            if i > 0 {
                // beta = (rho / rho_old) * (alpha / omega)
                anyhow::ensure!(
                    omega.is_finite() && omega != 0.0,
                    "BiCGSTAB breakdown: omega is zero or non-finite"
                );

                let beta = (rho / rho_old) * (alpha / omega);

                // p = r + beta * (p - omega * v)
                backend.axpy(&mut p, &v, &-omega);
                backend.xpay(&mut p, &r, &beta);
            }

            // v = A*p
            backend.matvec(matrix, &p, &mut v)?;

            // alpha = rho / (r_hat^T * v)
            let denominator = backend.dot(&r_hat, &v)?;

            anyhow::ensure!(
                denominator.is_finite() && denominator != 0.0,
                "BiCGSTAB breakdown: shadow residual product r_hat^T v is zero or non-finite"
            );

            alpha = rho / denominator;

            // s = r - alpha*v
            backend.copy(&r, &mut s);
            backend.axpy(&mut s, &v, &-alpha);

            // Check convergence before the second matrix-vector product.
            let ss = backend.dot(&s, &s)?;
            let s_norm = ss.sqrt();

            anyhow::ensure!(
                s_norm.is_finite(),
                "BiCGSTAB breakdown: intermediate residual is not finite"
            );

            if s_norm < tolerance {
                // x = x + alpha*p
                backend.axpy(x, &p, &alpha);

                return Ok(super::SolveReport {
                    iterations: i + 1,
                    initial_residual,
                    final_residual: s_norm,
                    converged: true,
                });
            }

            // t = A*s
            backend.matvec(matrix, &s, &mut t)?;

            // omega = (t^T * s) / (t^T * t)
            let ts = backend.dot(&t, &s)?;
            let tt = backend.dot(&t, &t)?;

            anyhow::ensure!(
                tt.is_finite() && tt > 0.0,
                "BiCGSTAB breakdown: t^T t is zero or non-finite"
            );

            omega = ts / tt;

            anyhow::ensure!(
                omega.is_finite() && omega != 0.0,
                "BiCGSTAB breakdown: omega is zero or non-finite"
            );

            // x = x + alpha*p + omega*s
            backend.axpy(x, &p, &alpha);
            backend.axpy(x, &s, &omega);

            // r = s - omega*t
            backend.copy(&s, &mut r);
            backend.axpy(&mut r, &t, &-omega);

            // Check convergence using the primal residual.
            let rr = backend.dot(&r, &r)?;
            final_residual = rr.sqrt();

            anyhow::ensure!(
                final_residual.is_finite(),
                "BiCGSTAB breakdown: residual is not finite"
            );

            if final_residual < tolerance {
                return Ok(super::SolveReport {
                    iterations: i + 1,
                    initial_residual,
                    final_residual,
                    converged: true,
                });
            }

            rho_old = rho;
        }

        Ok(super::SolveReport {
            iterations: self.config.max_iterations,
            initial_residual,
            final_residual,
            converged: false,
        })
    }
}