use std::sync::Arc;

use function_name::named;
use nalgebra::SMatrix;
use rstest::rstest;
use cfd::*;
use math::*;

use crate::assertions;
use crate::common::*;
use crate::plotting;

#[named]
#[rstest]
fn test_1d_diffusion_operator_cg_solver_cpu(mut simulation: Simulation<CPUBackend>, mesh_1d: Mesh<1>) -> anyhow::Result<()> {
    with_test_tracing(function_name!(), || {
        let packed = PackedMesh::from_mesh(&simulation.backend, &mesh_1d);

        let solver = ConjugateGradient::new(SolverConfig {
            max_iterations: 30,
            relative_tolerance: 1e-4,
            absolute_tolerance: 1e-4
        });

        
        let phi = ScalarField::<Dimensionless, R1>::new("phi");
        let nu = 2.0;
        let dt = 0.01;

        let mut phi = simulation.create_cell_field(
            &mesh_1d, 
            phi
        );

        add_1d_boundary_conditions(
            &mesh_1d, 
            &mut simulation, 
            &mut phi, 
            Arc::new(|_| scalar!(3.0))
        );

        simulation.fill(&mut phi, scalar!(0.0));
        
        let mut matrix = simulation.create_matrix(&mesh_1d);

        simulation.add_implicit_diffusion(&packed, &phi, nu, &mut matrix);
        simulation.add_implicit_ddt(&packed, &phi, dt, &mut matrix);

        let report = simulation.solve(&solver, &matrix, &mut phi);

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
            report.iterations <= 10,
            "Solver used more than n=10 iterations! Report: {}",
            report
        );

        Ok(())
    })
}


#[named]
#[rstest]
#[case(|_| scalar!(3.0), |_| scalar!(3.0), Some(scalar!(3.0)))]
#[case(|_| scalar!(3.0), |_| scalar!(0.0), None)]
fn test_1d_diffusion_operator_jpcg_solver_cpu(
    mut simulation: Simulation<CPUBackend>,
    mesh_1d: Mesh<1>,
    #[case] boundary_value: fn(SMatrix<f32, 1, 1>) -> SMatrix<f32, 1, 1>,
    #[case] init_values: fn(SMatrix<f32, 1, 1>) -> SMatrix<f32, 1, 1>,
    #[case] expected: Option<SMatrix<f32, 1, 1>>,
) -> anyhow::Result<()> {
    with_test_tracing(function_name!(), || {
        let packed = PackedMesh::from_mesh(&simulation.backend, &mesh_1d);

        let mut solver = PCG::<CPUBackend, 1, JacobiPreconditioner>::new(SolverConfig {
            max_iterations: 30,
            relative_tolerance: 1e-4,
            absolute_tolerance: 1e-4
        });

        
        let phi = ScalarField::<Dimensionless, R1>::new("phi");
        let nu = 2.0;
        let dt = 0.01;

        let mut exact = simulation.create_cell_field(
            &mesh_1d, 
            ScalarField::<Dimensionless, R1>::new("Exact"),
        );

        let mut phi = simulation.create_cell_field(
            &mesh_1d, 
            phi
        );

        add_1d_boundary_conditions(
            &mesh_1d, 
            &mut simulation, 
            &mut phi, 
            Arc::new(boundary_value)
        );

        simulation.fill_func(&mesh_1d, &mut phi, init_values);
        if let Some(v) = expected {
            simulation.fill(&mut exact, v);
        }
        
        let mut matrix = simulation.create_matrix(&mesh_1d);

        simulation.add_implicit_diffusion(&packed, &phi, nu, &mut matrix);
        simulation.add_implicit_ddt(&packed, &phi, dt, &mut matrix);

        simulation.prepare_preconditioner(&mut solver, &matrix);

        let report = simulation.solve(&solver, &matrix, &mut phi);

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
            report.iterations <= 10,
            "Solver used more than n=10 iterations! Report: {}",
            report
        );

        if expected.is_some() {
            assertions::assert_fields_close(
                phi.storage.get_values(), 
                exact.storage.get_values(), 
                1e-5, 
            |a| a.norm()
            )?;
        }

        Ok(())
    })
}

#[named]
#[rstest]
fn test_2d_diffusion_jpcg_solver_loop_cpu(
    mut simulation: Simulation<CPUBackend>,
    mesh: Mesh<2>,
) -> anyhow::Result<()> {
    with_test_tracing(function_name!(), || {
        let packed = PackedMesh::from_mesh(&simulation.backend, &mesh);

        let mut solver = PCG::<CPUBackend, 1, JacobiPreconditioner>::new(SolverConfig {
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

        add_2d_boundary_conditions(
            &mesh, 
            &mut simulation, 
            &mut phi, 
            Arc::new(|_| scalar!(0.0))
        );

        simulation.fill_func(&mesh, &mut phi, |pos| scalar!((1.0 - 2.0 * (pos.x - 0.5) * 2.0 * (pos.x - 0.5)) * (1.0 - 2.0 * (pos.y - 0.5) * 2.0 * (pos.y - 0.5))));
        
        let mut matrix = simulation.create_matrix(&mesh);

        simulation.add_implicit_diffusion(&packed, &phi, nu, &mut matrix);
        simulation.add_implicit_ddt(&packed, &phi, dt, &mut matrix);

        simulation.prepare_preconditioner(&mut solver, &matrix);

        for i in 0..100 {
            simulation.clear_source(&mut matrix);
            simulation.update_source_diffusion(&packed, &phi, nu, &mut matrix);
            simulation.update_source_ddt(&packed, &phi, dt, &mut matrix);

            let report = simulation.solve(&solver, &matrix, &mut phi);
                anyhow::ensure!(
                report.converged,
                "Solver did not converge! Report: {}",
                report
            );

            if i % 10 == 0 && PLOT_SOLUTIONS {
                plotting::plot_scalar(
                    &phi.storage.get_values().iter().map(|m| m.to_scalar()).collect::<Vec<f32>>(), 
                    40, 40, 
                    &format!("../logs/{}/phi_{}.png", function_name!(), i)
                ).unwrap();
            }
        }

        Ok(())
    })
}

#[named]
#[rstest]
fn test_1d_diffusion_bicg_solver_cpu(
    mut simulation: Simulation<CPUBackend>,
    mesh_1d: Mesh<1>,
) -> anyhow::Result<()> {
    with_test_tracing(function_name!(), || {
        let packed = PackedMesh::from_mesh(&simulation.backend, &mesh_1d);

        let solver = BiCGSTAB::new(SolverConfig {
            max_iterations: 30,
            relative_tolerance: 1e-4,
            absolute_tolerance: 1e-4
        });

        
        let phi = ScalarField::<Dimensionless, R1>::new("phi");
        let nu = 2.0;
        let dt = 0.01;

        let mut phi = simulation.create_cell_field(
            &mesh_1d, 
            phi
        );

        add_1d_boundary_conditions(
            &mesh_1d, 
            &mut simulation, 
            &mut phi, 
            Arc::new(|_| scalar!(3.0))
        );

        simulation.fill(&mut phi, scalar!(0.0));
        
        let mut matrix = simulation.create_matrix(&mesh_1d);

        simulation.add_implicit_diffusion(&packed, &phi, nu, &mut matrix);
        simulation.add_implicit_ddt(&packed, &phi, dt, &mut matrix);

        let report = simulation.solve(&solver, &matrix, &mut phi);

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
    })
}

#[named]
#[rstest]
fn test_1d_steady_state_conv_diff_bicg_solver_cpu() -> anyhow::Result<()> {
    with_test_tracing(function_name!(), || {
        let n = 200;
        let mesh = Mesh::uniform_1d(0.0, 1.0, n);
        let backend = CPUBackend {};
        let packed = PackedMesh::from_mesh(&backend, &mesh);
        let mut simulation = Simulation::new(backend);

        let solver = BiCGSTAB::new(SolverConfig {
            max_iterations: 1000,
            relative_tolerance: 1e-4,
            absolute_tolerance: 1e-4
        });

        
        let phi = ScalarField::<Dimensionless, R1>::new("phi");
        let v = ScalarField::<Velocity, R1>::new("velocity");
        let flux = div(v.expr()).create_field("flux");
        let nu = 1.0;

        let u = 3.0;
        const PHI_R: f32 = 1.0;
        const PHI_L: f32 = 2.0;
        let pe = u / nu;

        let mut phi = simulation.create_cell_field(
            &mesh, 
            phi
        );

        let mut v = simulation.create_face_field(
            &mesh, 
            v
        );

        let mut flux = simulation.create_face_field(
            &mesh, 
            flux
        );

        let mut exact = simulation.create_cell_field(
            &mesh,
            ScalarField::<Dimensionless, R1>::new("phi")
        );

        simulation.fill_func(&mesh, &mut exact, |pos| {
            scalar!(PHI_L + (PHI_R - PHI_L) * (
                (pe*pos.x).exp() - 1.0) / ((pe).exp() - 1.0)
            )
        });

        simulation.fill(&mut v, scalar!(3.0));
        simulation.face_flux(&mesh, &v, &mut flux);

        simulation.fill(&mut phi, scalar!(0.0));
        simulation.add_boundary_conditions(
            &mesh,
            &mut phi, 
            vec![
                ("Left boundary", Condition::FixedFuncValue(Arc::new(|_| scalar!(PHI_L)))),
                ("Right boundary", Condition::FixedFuncValue(Arc::new(|_| scalar!(PHI_R))))
            ]
        );

        
        let mut matrix = simulation.create_matrix(&mesh);

        simulation.add_implicit_diffusion(&packed, &phi, nu, &mut matrix);
        simulation.add_implicit_convection(&packed, &flux, &phi, &mut matrix);

        let report = simulation.solve(&solver, &matrix, &mut phi);

        println!("Solver report: {}", report);

        anyhow::ensure!(
            report.converged,
            "Solver did not converge! Report: {}",
            report
        );

        if PLOT_SOLUTIONS {
            plotting::plot_scalar(
                &exact.storage.get_values().iter().map(|m| m.to_scalar()).collect::<Vec<f32>>(), 
                n, 1, 
                &format!("../logs/{}/exact.png", function_name!())
            ).unwrap();

            plotting::plot_scalar(
                &phi.storage.get_values().iter().map(|m| m.to_scalar()).collect::<Vec<f32>>(), 
                n, 1, 
                &format!("../logs/{}/result.png", function_name!())
            ).unwrap();
        }

        assertions::assert_fields_close(
            phi.storage.get_values(), 
            exact.storage.get_values(), 
            1e-2, 
            |a| a.norm()
        )
    })
}

#[named]
#[rstest]
fn test_1d_transient_conv_bicg_solver_cpu(
    mut simulation: Simulation<CPUBackend>,
    mesh_1d: Mesh<1>,
) -> anyhow::Result<()> {
    with_test_tracing(function_name!(), || {
        let packed = PackedMesh::from_mesh(&simulation.backend, &mesh_1d);

        let solver = BiCGSTAB::new(SolverConfig {
            max_iterations: 30,
            relative_tolerance: 1e-4,
            absolute_tolerance: 1e-4
        });

        
        let phi = ScalarField::<Dimensionless, R1>::new("phi");
        let v = ScalarField::<Velocity, R1>::new("velocity");
        let flux = div(v.expr()).create_field("flux");
        let nu = 0.0;
        let dt = 0.01;
        let sigma = 0.1;

        let mut phi = simulation.create_cell_field(
            &mesh_1d, 
            phi
        );

        let mut v = simulation.create_face_field(
            &mesh_1d, 
            v
        );

        let mut flux = simulation.create_face_field(
            &mesh_1d, 
            flux
        );

        simulation.fill(&mut v, scalar!(3.0));
        simulation.face_flux(&mesh_1d, &v, &mut flux);

        simulation.fill_func(&mesh_1d, &mut phi, |pos| scalar!((-(pos.x-0.3).powf(2.0) / (2.0 * sigma * sigma)).exp()));

        simulation.add_boundary_conditions(
            &mesh_1d, 
            &mut phi, 
            vec![
                ("Left boundary", Condition::FixedValue(scalar!(0.0))),
                ("Right boundary", Condition::ZeroGradient)
            ]
        );

        
        let mut matrix = simulation.create_matrix(&mesh_1d);

        simulation.add_implicit_diffusion(&packed, &phi, nu, &mut matrix);
        simulation.add_implicit_convection(&packed, &flux, &phi, &mut matrix);
        simulation.add_implicit_ddt(&packed, &phi, dt, &mut matrix);

        for i in 0..10 {
            simulation.clear_source(&mut matrix);
            simulation.update_source_diffusion(&packed, &phi, nu, &mut matrix);
            simulation.update_source_convection(&packed, &flux, &phi, &mut matrix);
            simulation.update_source_ddt(&packed, &phi, dt, &mut matrix);

            let report = simulation.solve(&solver, &matrix, &mut phi);
            anyhow::ensure!(
                report.converged,
                "Solver did not converge! Report: {}",
                report
            );

            
            if i % 1 == 0 && PLOT_SOLUTIONS {
                plotting::plot_scalar(
                    &phi.storage.get_values().iter().map(|m| m.to_scalar()).collect::<Vec<f32>>(), 
                    10, 1, 
                    &format!("../logs/{}/conv_diff_phi_{}.png", function_name!(), i)
                ).unwrap();
            }
        }

        Ok(())
    })
}

