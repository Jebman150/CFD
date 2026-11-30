use nalgebra::SMatrix;
use rstest::rstest;
use cfd::*;
use math::*;

#[rstest]
fn test_1d_diffusion_operator_creation_cpu() -> anyhow::Result<()> {
    let mesh = Mesh::uniform_1d(0.0, 1.0, 10);
    let backend = CPUBackend {};

    let mut simulation = Simulation::new(backend);

    let phi = ScalarField::<Dimensionless, R1>::new("phi");
    let nu = 2.0;
    let dt = 0.01;

    let mut phi = simulation.create_cell_field(
        &mesh, 
        phi
    );

    simulation.add_boundary_conditions(
        &mesh, 
        &mut phi, 
        vec![
            ("Left boundary", Condition::FixedValue(scalar!(3.0))),
            ("Right boundary", Condition::FixedValue(scalar!(3.0)))
        ]
    );

    simulation.fill(&mut phi, scalar!(3.0));
    
    let mut matrix = simulation.create_fv_matrix(&mesh);

    simulation.add_implicit_diffusion(&mesh, &phi, nu, &mut matrix);
    simulation.add_implicit_ddt(&mesh, &phi, dt, &mut matrix);

    let tol = 1e-4;

    for (i, v) in matrix.diagonal.get_values().iter().enumerate() {
        anyhow::ensure!(
            (v - 50.0).abs() < tol,
            "Inexpected diagonal value {} at index {}",
            v,
            i
        );
    }
    for (i, v) in matrix.upper.get_values().iter().enumerate() {
        if i == 0 || i == 10 {
            anyhow::ensure!(
                (v - 0.0).abs() < tol,
                "Inexpected upper value {} at index {}",
                v,
                i
            );
        } else {
            anyhow::ensure!(
                (v - -20.0).abs() < tol,
                "Inexpected upper value {} at index {}",
                v,
                i
            );
        }
    }
    for (i, v) in matrix.lower.get_values().iter().enumerate() {
        if i == 0 || i == 10 {
            anyhow::ensure!(
                (v - 0.0).abs() < tol,
                "Inexpected lower value {} at index {}",
                v,
                i
            );
        } else {
            anyhow::ensure!(
                (v - -20.0).abs() < tol,
                "Inexpected lower value {} at index {}",
                v,
                i
            );
        }
    }
    for (i, v) in matrix.source.get_values().iter().enumerate() {
        if i == 0 || i == 9 {
            anyhow::ensure!(
                (v - scalar!(90.0)).abs().norm() < tol,
                "Inexpected lower value {} at index {}",
                v,
                i
            );
        } else {
            anyhow::ensure!(
                (v - scalar!(30.0)).abs().norm() < tol,
                "Inexpected source value {} at index {}",
                v,
                i
            );
        }
    }

    let mut result = simulation.create_cell_field(
        &mesh, 
        ScalarField::<Dimensionless, R1>::new("result")
    );
    
    simulation.matvec(&mesh, &matrix, &phi, &mut result);

    for (r, e) in result.storage.get_values().iter().zip(matrix.source.get_values().iter()) {
        anyhow::ensure!(
            (r - e).abs().norm() < tol,
            "Inexpected result value {} expected {}",
            r,
            e
        );
    }

    Ok(())
}

#[rstest]
fn test_1d_diffusion_operator_cg_solver_cpu() -> anyhow::Result<()> {
    let mesh = Mesh::uniform_1d(0.0, 1.0, 10);
    let backend = CPUBackend {};
    let mut simulation = Simulation::new(backend);

    let solver = ConjugateGradient::new(SolverConfig {
        max_iterations: 30,
        relative_tolerance: 1e-4,
        absolute_tolerance: 1e-4
    });

    
    let phi = ScalarField::<Dimensionless, R1>::new("phi");
    let nu = 2.0;
    let dt = 0.01;

    let mut phi = simulation.create_cell_field(
        &mesh, 
        phi
    );

    simulation.add_boundary_conditions(
        &mesh, 
        &mut phi, 
        vec![
            ("Left boundary", Condition::FixedValue(scalar!(3.0))),
            ("Right boundary", Condition::FixedValue(scalar!(3.0)))
        ]
    );

    simulation.fill(&mut phi, scalar!(0.0));
    
    let mut matrix = simulation.create_fv_matrix(&mesh);

    simulation.add_implicit_diffusion(&mesh, &phi, nu, &mut matrix);
    simulation.add_implicit_ddt(&mesh, &phi, dt, &mut matrix);

    let report = simulation.solve(&mesh, &solver, &matrix, &mut phi);

    println!("Solver report: {}", report);

    anyhow::ensure!(
        report.converged,
        "Solver did not converge! Report: {}",
        report
    );

    anyhow::ensure!(
        report.final_residual < 1e-4,
        "Solver converged but the residual is still large! Report: {}",
        report
    );

    anyhow::ensure!(
        report.iterations < 10,
        "Solver used more than n=10 iterations! Report: {}",
        report
    );

    Ok(())
}

#[rstest]
fn test_1d_diffusion_operator_jpcg_solver_cpu() -> anyhow::Result<()> {
    let mesh = Mesh::uniform_1d(0.0, 1.0, 10);
    let backend = CPUBackend {};
    let mut simulation = Simulation::new(backend);

    let mut solver = PCG::<CPUBackend, JacobiPreconditioner>::new(SolverConfig {
        max_iterations: 30,
        relative_tolerance: 1e-4,
        absolute_tolerance: 1e-4
    });

    
    let phi = ScalarField::<Dimensionless, R1>::new("phi");
    let nu = 2.0;
    let dt = 0.01;

    let mut phi = simulation.create_cell_field(
        &mesh, 
        phi
    );

    simulation.add_boundary_conditions(
        &mesh, 
        &mut phi, 
        vec![
            ("Left boundary", Condition::FixedValue(scalar!(3.0))),
            ("Right boundary", Condition::FixedValue(scalar!(3.0)))
        ]
    );

    simulation.fill(&mut phi, scalar!(0.0));
    
    let mut matrix = simulation.create_fv_matrix(&mesh);

    simulation.add_implicit_diffusion(&mesh, &phi, nu, &mut matrix);
    simulation.add_implicit_ddt(&mesh, &phi, dt, &mut matrix);

    simulation.prepare_preconditioner(&mut solver, &matrix);

    let report = simulation.solve(&mesh, &solver, &matrix, &mut phi);

    println!("Solver report: {}", report);

    anyhow::ensure!(
        report.converged,
        "Solver did not converge! Report: {}",
        report
    );

    anyhow::ensure!(
        report.final_residual < 1e-4,
        "Solver converged but the residual is still large! Report: {}",
        report
    );

    anyhow::ensure!(
        report.iterations < 10,
        "Solver used more than n=10 iterations! Report: {}",
        report
    );

    Ok(())
}

#[rstest]
fn test_2d_diffusion_operator_jpcg_solver_cpu() -> anyhow::Result<()> {
    let mesh = Mesh::uniform_2d([0.0, 1.0], [0.0, 1.0], 40);
    let backend = CPUBackend {};
    let mut simulation = Simulation::new(backend);

    let mut solver = PCG::<CPUBackend, JacobiPreconditioner>::new(SolverConfig {
        max_iterations: 1000,
        relative_tolerance: 1e-4,
        absolute_tolerance: 1e-4
    });

    
    let phi = ScalarField::<Dimensionless>::new("phi");
    let nu = 2.0;
    let dt = 0.01;

    let mut phi = simulation.create_cell_field(
        &mesh, 
        phi
    );

    simulation.add_boundary_conditions(
        &mesh, 
        &mut phi, 
        vec![
            ("Left boundary", Condition::FixedValue(scalar!(3.0))),
            ("Right boundary", Condition::FixedValue(scalar!(3.0))),
            ("Top boundary", Condition::FixedValue(scalar!(3.0))),
            ("Bottom boundary", Condition::FixedValue(scalar!(3.0)))
        ]
    );

    simulation.fill(&mut phi, scalar!(0.0));
    
    let mut matrix = simulation.create_fv_matrix(&mesh);

    simulation.add_implicit_diffusion(&mesh, &phi, nu, &mut matrix);
    simulation.add_implicit_ddt(&mesh, &phi, dt, &mut matrix);

    simulation.prepare_preconditioner(&mut solver, &matrix);

    let report = simulation.solve(&mesh, &solver, &matrix, &mut phi);

    println!("Solver report: {}", report);

    anyhow::ensure!(
        report.converged,
        "Solver did not converge! Report: {}",
        report
    );

    anyhow::ensure!(
        report.final_residual < 1e-4 + report.initial_residual * 1e-4,
        "Solver converged but the residual is still large! Report: {}",
        report
    );

    anyhow::ensure!(
        report.iterations < 40*40,
        "Solver used more than n=800 iterations! Report: {}",
        report
    );

    Ok(())
}

#[rstest]
fn test_2d_diffusion_jpcg_solver_loop_cpu() -> anyhow::Result<()> {
    let mesh = Mesh::uniform_2d([0.0, 1.0], [0.0, 1.0], 40);
    let backend = CPUBackend {};
    let mut simulation = Simulation::new(backend);

    let mut solver = PCG::<CPUBackend, JacobiPreconditioner>::new(SolverConfig {
        max_iterations: 1000,
        relative_tolerance: 1e-4,
        absolute_tolerance: 1e-4
    });

    
    let phi = ScalarField::<Dimensionless>::new("phi");
    let nu = 0.1;
    let dt = 0.01;

    let mut phi = simulation.create_cell_field(
        &mesh, 
        phi
    );

    simulation.add_boundary_conditions(
        &mesh, 
        &mut phi, 
        vec![
            ("Left boundary", Condition::FixedValue(scalar!(0.0))),
            ("Right boundary", Condition::FixedValue(scalar!(0.0))),
            ("Top boundary", Condition::FixedValue(scalar!(0.0))),
            ("Bottom boundary", Condition::FixedValue(scalar!(0.0)))
        ]
    );

    simulation.fill_func(&mesh, &mut phi, |pos| scalar!((1.0 - 2.0 * (pos.x - 0.5) * 2.0 * (pos.x - 0.5)) * (1.0 - 2.0 * (pos.y - 0.5) * 2.0 * (pos.y - 0.5))));
    
    let mut matrix = simulation.create_fv_matrix(&mesh);

    simulation.add_implicit_diffusion(&mesh, &phi, nu, &mut matrix);
    simulation.add_implicit_ddt(&mesh, &phi, dt, &mut matrix);

    simulation.prepare_preconditioner(&mut solver, &matrix);

    for i in 0..100 {
        simulation.clear_source(&mut matrix);
        simulation.update_source_diffusion(&mesh, &phi, nu, &mut matrix);
        simulation.update_source_ddt(&mesh, &phi, dt, &mut matrix);

        let report = simulation.solve(&mesh, &solver, &matrix, &mut phi);
            anyhow::ensure!(
            report.converged,
            "Solver did not converge! Report: {}",
            report
        );

        //println!("Iterations: {}", report.iterations);

        /*if i % 10 == 0 {
            plotting::plot_scalar(
                &phi.storage.get_values().iter().map(|m| m.to_scalar()).collect::<Vec<f32>>(), 
                40, 40, 
                &format!("../logs/phi_{}.png", i)
            ).unwrap();
        }*/
    }

    Ok(())
}