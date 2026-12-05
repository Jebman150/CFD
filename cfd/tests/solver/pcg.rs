use cfd::CPUBackend;
use cfd::SolverConfig;
use rstest::*;

use cfd::JacobiPreconditioner;
use cfd::PCG;
use cfd::LinearSolver;
use cfd::PreconditionedLinearSolver;

use crate::common::*;
use crate::solver::matrix::MatrixProblem;
use crate::solver::problems::*;
use crate::solver::assertions::*;

#[rstest]
#[case::diagonal(diagonal_system())]
#[case::small_spd(small_spd_system())]
#[case::poisson_1d(poisson_1d(32))]
fn jpcg_solves_spd_systems<const K: usize>(
    cpu_backend: CPUBackend,
    #[case] problem: MatrixProblem<1, K>,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        problem.properties.symmetric && problem.properties.positive_definite && problem.properties.nonsingular,
        "Invalid problem for this type of test. Needed regular spd matrix. Properties: {:?}",
        problem.properties
    );

    assert_solution(
        &cpu_backend,
        &problem,
        |matrix, output| {
            let mut solver = PCG::<CPUBackend, 1, JacobiPreconditioner>::new(SolverConfig::default());
            solver.prepare_precon(&cpu_backend, &matrix)?;
            solver.solve(&cpu_backend, &matrix, output)
        },
        SolverExpectation {
            tolerance: 1e-5,
            max_iterations: problem.diagonal.len(),
            converges: true
        },
    )
}