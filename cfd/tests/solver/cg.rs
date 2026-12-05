use cfd::CPUBackend;
use rstest::*;

use cfd::ConjugateGradient;
use cfd::LinearSolver;

use crate::common::*;
use crate::solver::matrix::MatrixProblem;
use crate::solver::problems::*;
use crate::solver::assertions::*;

#[rstest]
#[case::diagonal(diagonal_system())]
#[case::small_spd(small_spd_system())]
#[case::poisson_1d(poisson_1d(32))]
#[case::poisson_2d(poisson_2d(8, 8))]
fn cg_solves_spd_systems<const K: usize>(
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
            ConjugateGradient::default().solve(&cpu_backend, &matrix, output)
        },
        SolverExpectation {
            tolerance: 1e-4,
            max_iterations: problem.diagonal.len(),
            converges: true
        },
    )
}