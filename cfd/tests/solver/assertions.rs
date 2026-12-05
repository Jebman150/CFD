use cfd::{Backend, BlockEllMatrix, SolveReport};
use nalgebra::SMatrix;

use crate::solver::matrix::{MatrixProblem, materialize};

use crate::assertions::*;

pub struct SolverExpectation {
    pub tolerance: f32,
    pub max_iterations: usize,
    pub converges: bool,
}

pub fn assert_solution<B, S, const D: usize, const K: usize>(
    backend: &B,
    problem: &MatrixProblem<D, K>,
    solve: S,
    expectation: SolverExpectation,
) -> anyhow::Result<()>
where
    B: Backend,
    S: FnOnce(
        BlockEllMatrix<B, D>,
        &mut B::Storage<SMatrix<f32, D, 1>>
    ) -> anyhow::Result<SolveReport>,
{
    let matrix = materialize(problem, backend);
    let mut output = backend.allocate_with_like(&matrix.source, SMatrix::zeros());

    let report = solve(matrix, &mut output)?;

    let solution = backend.download(&output);

    let expected = &problem.expected_solution;

    if expectation.converges {
        anyhow::ensure!(
            report.converged,
            "Solver did not converge on problem {}! Convergence was expected. {}",
            problem.name,
            report
        );
    } else {
        anyhow::ensure!(
            report.converged,
            "Solver did converge on problem {}! Divergence was actually expected. {}",
            problem.name,
            report
        );
    }

    match assert_fields_close(
        &solution,
        expected,
        expectation.tolerance,
        |a| a.norm()
    ) {
        Ok(_) => todo!(),
        Err(_) => todo!(),
    }

    anyhow::ensure!(
        report.iterations <= expectation.max_iterations,
        "Solver took more iterations than expected for problem {} (expected less than {} iterations): {}",
        problem.name,
        expectation.max_iterations + 1,
        report
    );

    Ok(())
}