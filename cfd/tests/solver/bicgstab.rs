use cfd::CPUBackend;
use cfd::SolverConfig;
use rstest::*;

use cfd::BiCGSTAB;
use cfd::LinearSolver;

use crate::common::*;
use crate::solver::matrix::MatrixProblem;
use crate::solver::problems::*;
use crate::solver::assertions::*;

#[rstest]
#[case::diagonal(diagonal_system())]
#[case::small_spd(small_spd_system())]
#[case::nonsymmetric(nonsymmetric_system())]
#[case::poisson_1d(poisson_1d(32))]
fn bicgstab_solves_nonsingular_systems<const K: usize>(
    cpu_backend: CPUBackend,
    #[case] problem: MatrixProblem<1, K>,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        problem.properties.nonsingular,
        "Invalid problem for this type of test. Needed regular matrix. Properties: {:?}",
        problem.properties
    );

    assert_solution(
        &cpu_backend,
        &problem,
        |matrix, output| {
            BiCGSTAB::new(SolverConfig::default())
                .solve(&cpu_backend, &matrix, output)
        },
        SolverExpectation {
            tolerance: 1e-5,
            max_iterations: problem.diagonal.len(),
            converges: true
        },
    )
}