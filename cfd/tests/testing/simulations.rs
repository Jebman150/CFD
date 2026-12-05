use std::f32::consts::PI;
use std::sync::Arc;

use function_name::named;
#[cfg(test)]
use nalgebra::SVector;
use rstest::rstest;
use cfd::*;
use math::*;

use crate::assertions::*;
use crate::common::*;
use crate::plotting;

const SIGMA: f32 = 0.5;

#[named]
#[rstest]
#[case(
    "case_1",
    |_| SVector::<f32, 2>::new(2.0, 3.0),
    |_| SVector::<f32, 2>::new(2.0, 3.0),
)]
#[case(
    "case_2",
    |pos: SVector<f32, 2>| SVector::<f32, 2>::new(
        (-(pos.x-0.3)*(pos.x-0.3)/(2.0*SIGMA*SIGMA)).exp(),
        (-(pos.x-0.3)*(pos.x-0.3)/(2.0*SIGMA*SIGMA)).exp(),
    ),
    |pos: SVector<f32, 2>| SVector::<f32, 2>::new(
        (-(pos.x-0.3)*(pos.x-0.3)/(2.0*SIGMA*SIGMA)).exp(),
        (-(pos.x-0.3)*(pos.x-0.3)/(2.0*SIGMA*SIGMA)).exp(),
    ),
)]
#[case(
    "case_3",
    |pos: SVector<f32, 2>| SVector::<f32, 2>::new(
        (PI * pos.x).sin()*(PI * pos.y).sin(),
        2.0*(PI * pos.x).sin()*(PI * pos.y).sin(),
    ),
    |_| SVector::<f32, 2>::new(0.0, 0.0),
)]
fn test_2d_transient_conv_diff_velocity_cpu(
    mut simulation: Simulation<CPUBackend>,
    mesh: Mesh<2>,
    #[case] case_name: &str,
    #[case] velocity_init: fn(SVector<f32, 2>) -> SVector<f32, 2>,
    #[case] boundary_velocity: fn(SVector<f32, 2>) -> SVector<f32, 2>,
) -> anyhow::Result<()> {
    with_test_tracing(function_name!(), || {
        let packed = PackedMesh::from_mesh(&simulation.backend, &mesh);

        let solver = BiCGSTAB::new(SolverConfig {
            max_iterations: 1000,
            relative_tolerance: 1e-4,
            absolute_tolerance: 1e-4
        });

        let nu = 0.5;
        let dt = 0.01;

        let p = ScalarField::<Pressure>::new("P");
        let grad_p = grad(p.expr()).create_field("grad p");

        let mut velocity = simulation.create_cell_field(
            &mesh,
            VectorField2::<Velocity>::new("U"),
        );

        let mut pressure = simulation.create_cell_field(
            &mesh,
            ScalarField::<Pressure>::new("P"),
        );

        let mut grad_p = simulation.create_cell_field(
            &mesh,
            grad_p
        );

        let mut grad_p_t = simulation.create_cell_field(
            &mesh,
            VectorField2::new("grad p T")
        );

        let mut velocity_face = simulation.create_face_field(
            &mesh,
            VectorField2::<Velocity>::new("Uf"),
        );

        let mut flux = simulation.create_face_field(
            &mesh,
            ScalarField::<Dimensionless>::new("phi"),
        );

        simulation.fill_func(&mesh, &mut velocity, velocity_init);

        let init_func = Arc::new(boundary_velocity);
        simulation.add_boundary_conditions(
            &mesh, 
            &mut velocity, 
            vec![
                ("Left boundary", Condition::FixedFuncValue(init_func.clone())),
                ("Right boundary", Condition::ZeroGradient),
                ("Top boundary", Condition::ZeroGradient),
                ("Bottom boundary", Condition::FixedFuncValue(init_func.clone()))
            ]
        );

        add_2d_boundary_conditions(
            &mesh, 
            &mut simulation, 
            &mut pressure, 
            Arc::new(|_| scalar!(0.0))
        );

        simulation.gradient(&packed, &pressure, &mut grad_p);
        simulation.transpose(&grad_p, &mut grad_p_t);
        
        simulation.interpolate_to_faces(&packed, &velocity, &mut velocity_face);
        simulation.face_flux(&mesh, &velocity_face, &mut flux);

        let mut momentum_matrix = simulation.create_matrix(&mesh);

        simulation.add_implicit_diffusion(&packed, &velocity, nu, &mut momentum_matrix);
        simulation.add_implicit_convection(&packed, &flux, &velocity, &mut momentum_matrix);
        simulation.add_implicit_ddt(&packed, &velocity, dt, &mut momentum_matrix);
        simulation.add_source(&mesh, &grad_p_t, -1.0, &mut momentum_matrix);


        let report = simulation.solve(&solver, &momentum_matrix, &mut velocity);
        anyhow::ensure!(
            report.converged,
            "Solver did not converge! Report: {}",
            report
        );

        for i in 0..10 {
            simulation.clear_source(&mut momentum_matrix);
            simulation.update_source_diffusion(&packed, &velocity, nu, &mut momentum_matrix);
            simulation.update_source_convection(&packed, &flux, &velocity, &mut momentum_matrix);
            simulation.update_source_ddt(&packed, &velocity, dt, &mut momentum_matrix);

            let report = simulation.solve(&solver, &momentum_matrix, &mut velocity);
            anyhow::ensure!(
                report.converged,
                "Solver did not converge! Report: {}",
                report
            );

            
            if i % 1 == 0 && PLOT_SOLUTIONS {
                plotting::plot_vector(
                    &velocity.storage.get_values().iter().map(|m| [m.x, m.y]).collect::<Vec<[f32; 2]>>(), 
                    40, 40,
                    &format!("../logs/{}_{}/velocity_{}.png", function_name!(), case_name, i)
                ).unwrap();
            }
        }

        Ok(())
    })
}

#[named]
#[rstest]
#[case(
    "case_1",
    |_| SVector::<f32, 2>::new(2.0, 3.0),
    |_| SVector::<f32, 2>::new(2.0, 3.0),
)]
fn test_2d_pressure_correction_trivial_cpu(
    mut simulation: Simulation<CPUBackend>,
    mesh: Mesh<2>,
    #[case] case_name: &str,
    #[case] velocity_init: fn(SVector<f32, 2>) -> SVector<f32, 2>,
    #[case] boundary_velocity: fn(SVector<f32, 2>) -> SVector<f32, 2>,
) -> anyhow::Result<()> {
    with_test_tracing(function_name!(), || {
        let packed = PackedMesh::from_mesh(&simulation.backend, &mesh);

        let solver = BiCGSTAB::new(SolverConfig {
            max_iterations: 1000,
            relative_tolerance: 1e-4,
            absolute_tolerance: 1e-4
        });

        let cg = ConjugateGradient::new(SolverConfig {
            max_iterations: 1000,
            relative_tolerance: 1e-4,
            absolute_tolerance: 1e-4
        });

        let nu = 0.5;
        let dt = 0.01;

        let velocity_field = VectorField2::<Velocity>::new("U");
        let velocity_correction_field = VectorField2::<Velocity>::new("Ucorr");
        let pressure_field = ScalarField::<Pressure>::new("P");
        let pressure_correction_field = ScalarField::<Pressure>::new("Pcorr");
        let grad_p_field = grad(pressure_field.expr()).create_field("Grad p");

        let velocity_face = VectorField2::<Velocity>::new("Uf");
        let flux_field = ScalarField::<Dimensionless>::new("flux");

        let r_au = ScalarField::<Dimensionless>::new("R_au");
        let r_au_face = ScalarField::<Dimensionless>::new("R_au_face");

        let mut velocity = simulation.create_cell_field(&mesh, velocity_field);
        let mut velocity_correction = simulation.create_cell_field(&mesh, velocity_correction_field);
        let mut pressure = simulation.create_cell_field(&mesh, pressure_field);
        let mut pressure_correction = simulation.create_cell_field(&mesh, pressure_correction_field);
        let mut grad_p = simulation.create_cell_field(&mesh, grad_p_field);
        let mut grad_p_t = simulation.create_cell_field(&mesh, VectorField2::new("grad p T"));

        let mut velocity_face = simulation.create_face_field(&mesh, velocity_face);
        let mut flux = simulation.create_face_field(&mesh, flux_field);

        let mut r_au = simulation.create_cell_field(&mesh, r_au);
        let mut r_au_face = simulation.create_face_field(&mesh, r_au_face);

        let mut momentum_matrix = simulation.create_matrix(&mesh);
        let mut pressure_matrix = simulation.create_matrix(&mesh);

        simulation.fill_func(&mesh, &mut velocity, velocity_init);

        let init_func = Arc::new(boundary_velocity);
        simulation.add_boundary_conditions(
            &mesh, 
            &mut velocity, 
            vec![
                ("Left boundary", Condition::FixedFuncValue(init_func.clone())),
                ("Right boundary", Condition::FixedFuncValue(init_func.clone())),
                ("Top boundary", Condition::FixedFuncValue(init_func.clone())),
                ("Bottom boundary", Condition::FixedFuncValue(init_func.clone()))
            ]
        );

        simulation.add_boundary_conditions(
            &mesh, 
            &mut pressure, 
            vec![
                ("Left boundary", Condition::FixedValue(scalar!(0.0))),
                ("Right boundary", Condition::ZeroGradient),
                ("Top boundary", Condition::ZeroGradient),
                ("Bottom boundary", Condition::ZeroGradient)
            ]
        );

        simulation.add_boundary_conditions(
            &mesh, 
            &mut pressure_correction, 
            vec![
                ("Left boundary", Condition::ZeroGradient),
                ("Right boundary", Condition::FixedValue(scalar!(0.0))),
                ("Top boundary", Condition::FixedValue(scalar!(0.0))),
                ("Bottom boundary", Condition::ZeroGradient)
            ]
        );

        simulation.add_boundary_conditions(
            &mesh,
            &mut r_au,
            vec![
                ("Left boundary", Condition::ZeroGradient),
                ("Right boundary", Condition::ZeroGradient),
                ("Top boundary", Condition::ZeroGradient),
                ("Bottom boundary", Condition::ZeroGradient),
            ]
        );

        simulation.gradient(&packed, &pressure, &mut grad_p);
        simulation.transpose(&grad_p, &mut grad_p_t);
        
        simulation.interpolate_to_faces(&packed, &velocity, &mut velocity_face);
        simulation.face_flux(&mesh, &velocity_face, &mut flux);

        simulation.clear_source(&mut momentum_matrix);
        simulation.add_implicit_diffusion(&packed, &velocity, nu, &mut momentum_matrix);
        simulation.add_implicit_convection(&packed, &flux, &velocity, &mut momentum_matrix);
        simulation.add_implicit_ddt(&packed, &velocity, dt, &mut momentum_matrix);
        simulation.add_source(&mesh, &grad_p_t, -1.0, &mut momentum_matrix);

        let momentum_report = simulation.solve(&solver, &momentum_matrix, &mut velocity);

        simulation.update_boundary_conditions(&mesh, &mut velocity);
        
        simulation.interpolate_to_faces(&packed, &velocity, &mut velocity_face);
        simulation.face_flux(&mesh, &velocity_face, &mut flux);

        simulation.reciprocal(&momentum_matrix, &mut r_au);
        simulation.update_boundary_conditions(&mesh, &mut r_au);
        simulation.interpolate_to_faces(&packed, &r_au, &mut r_au_face);
        
        simulation.clear_source(&mut pressure_matrix);
        simulation.add_implicit_diffusion_field_factor(&packed, &pressure_correction, &r_au_face, &mut pressure_matrix);
        simulation.add_div_source(&mesh, &flux, -1.0, &mut pressure_matrix);

        let pressure_report = simulation.solve(&cg, &pressure_matrix, &mut pressure_correction);

        simulation.update_boundary_conditions(&mesh, &mut pressure_correction);

        simulation.gradient(&packed, &pressure_correction, &mut grad_p);
        simulation.transpose(&grad_p, &mut grad_p_t);
        simulation.mul_elementwise(&grad_p_t, &r_au, &mut velocity_correction);
        simulation.axpy(&mut velocity, &velocity_correction, -1.0);

        simulation.update_boundary_conditions(&mesh, &mut velocity);

        simulation.correct_face_flux(
            &mesh,
            &pressure_correction,
            &r_au_face,
            &mut flux
        );

        let flux_corr = flux.storage.get_values().to_vec();

        let div_after = max_flux_divergence(
            &mesh,
            &flux_corr
        );

        simulation.axpy(&mut pressure, &pressure_correction, 1.0);
        simulation.update_boundary_conditions(&mesh, &mut pressure);

        anyhow::ensure!(
            momentum_report.converged,
            "Momentum solver did not converge! Report: {}",
            momentum_report
        );

        anyhow::ensure!(
            pressure_report.converged,
            "Pressure solver did not converge! Report: {}",
            pressure_report
        );

        if PLOT_SOLUTIONS {
            plotting::plot_vector(
                &velocity.storage.get_values().iter().map(|m| [m.x, m.y]).collect::<Vec<[f32; 2]>>(), 
                40, 40,
                &format!("../logs/{}_{}/velocity.png", function_name!(), case_name)
            ).unwrap();
        }

        if PLOT_SOLUTIONS {
            plotting::plot_scalar(
                &pressure.storage.get_values().iter().map(|m| m.to_scalar()).collect::<Vec<f32>>(), 
                40, 40,
                &format!("../logs/{}_{}/pressure.png", function_name!(), case_name)
            ).unwrap();
        }

        let max_velocity_error = velocity.storage.get_values()
            .iter()
            .map(|u| {
                (u - SVector::<f32, 2>::new(2.0, 3.0)).norm()
            })
            .fold(0.0_f32, f32::max);

        let max_pressure_correction = pressure_correction.storage
            .get_values()
            .iter()
            .map(|p| p.to_scalar().abs())
            .fold(0.0_f32, f32::max);

        anyhow::ensure!(
            max_pressure_correction < 1e-5,
            "Unexpected pressure correction {}",
            max_pressure_correction
        );

        anyhow::ensure!(
            max_velocity_error < 1e-5,
            "Velocity error too high: {}",
            max_velocity_error
        );

        anyhow::ensure!(
            div_after < 1e-5,
            "Divergence updated not zero {}",
            div_after
        );

        Ok(())
    })
}

#[named]
#[rstest]
fn test_1d_pressure_correction_cpu(
    mut simulation: Simulation<CPUBackend>,
    mesh_1d: Mesh<1>,
) -> anyhow::Result<()> {
    with_test_tracing(function_name!(), || {
        let packed = PackedMesh::from_mesh(&simulation.backend, &mesh_1d);

        let velocity_field = ScalarField::<Velocity, R1>::new("U");
        let velocity_correction_field = ScalarField::<Velocity, R1>::new("Ucorr");

        let pressure_field = ScalarField::<Pressure, R1>::new("P");
        let pressure_correction_field = ScalarField::<Pressure, R1>::new("Pcorr");
        let grad_p_field = grad(pressure_field.expr()).create_field("Grad p");

        let flux = ScalarField::<Dimensionless, R1>::new("flux");

        let r_au = ScalarField::<Dimensionless, R1>::new("R_au");
        let r_au_face = ScalarField::<Dimensionless, R1>::new("R_au_face");

        let mut velocity = simulation.create_cell_field(&mesh_1d, velocity_field);
        let mut velocity_correction = simulation.create_cell_field(&mesh_1d, velocity_correction_field);
        let mut flux = simulation.create_face_field(&mesh_1d, flux);

        let mut pressure = simulation.create_cell_field(&mesh_1d, pressure_field);
        let mut grad_p = simulation.create_cell_field(&mesh_1d, grad_p_field);
        let mut grad_p_t = simulation.create_cell_field(&mesh_1d, ScalarField::new("grad p T"));

        let mut pressure_correction = simulation.create_cell_field(&mesh_1d, pressure_correction_field);

        let mut r_au = simulation.create_cell_field(&mesh_1d, r_au);
        let mut r_au_face = simulation.create_face_field(&mesh_1d, r_au_face);

        simulation.fill_func(&mesh_1d, &mut flux, |pos| {
            if pos.x < 0.5 {
                scalar!(2.0 * pos.x)
            } else {
                scalar!(2.0*(1.0-pos.x))
            }
        });

        simulation.fill_func(&mesh_1d, &mut pressure_correction, |pos| {
            if pos.x < 0.5 {
                scalar!(pos.x * pos.x)
            } else {
                scalar!(2.0*pos.x-(pos.x*pos.x)-0.5)
            }
        });

        simulation.fill(&mut r_au, scalar!(1.0));
        simulation.fill(&mut r_au_face, scalar!(1.0));

        simulation.update_boundary_conditions(&mesh_1d, &mut pressure_correction);

        simulation.gradient(&packed, &pressure_correction, &mut grad_p);
        simulation.transpose(&grad_p, &mut grad_p_t);
        simulation.mul_elementwise(&grad_p_t, &r_au, &mut velocity_correction);
        simulation.axpy(&mut velocity, &velocity_correction, -1.0);

        simulation.update_boundary_conditions(&mesh_1d, &mut velocity);

        simulation.correct_face_flux(
            &mesh_1d,
            &pressure_correction,
            &r_au_face,
            &mut flux
        );

        simulation.axpy(&mut pressure, &pressure_correction, 1.0);
        simulation.update_boundary_conditions(&mesh_1d, &mut pressure);

        Ok(())
    })
}

#[named]
#[rstest]
fn test_2d_full_simulation_cpu(
    mut simulation: Simulation<CPUBackend>,
) -> anyhow::Result<()> {
    with_test_tracing(function_name!(), || {
        let mesh = Mesh::uniform_2d([0.0, 1.0], [0.0, 1.0], 40);
        let packed = PackedMesh::from_mesh(&simulation.backend, &mesh);

        let solver = BiCGSTAB::new(SolverConfig {
            max_iterations: 1000,
            relative_tolerance: 1e-4,
            absolute_tolerance: 1e-4
        });

        let cg = ConjugateGradient::new(SolverConfig {
            max_iterations: 1000,
            relative_tolerance: 1e-4,
            absolute_tolerance: 1e-4
        });

        let nu = 0.05;
        let dt = 0.01;
        const BOUNDARY_THICKNESS: f32 = 0.1;

        let velocity_field = VectorField2::<Velocity>::new("U");
        let velocity_correction_field = VectorField2::<Velocity>::new("Ucorr");
        let divergence = div(velocity_field.expr()).create_field("Divergence");
        let pressure_field = ScalarField::<Pressure>::new("P");
        let pressure_correction_field = ScalarField::<Pressure>::new("Pcorr");
        let grad_p_field = grad(pressure_field.expr()).create_field("Grad p");

        let velocity_face = VectorField2::<Velocity>::new("Uf");
        let flux_field = ScalarField::<Dimensionless>::new("flux");

        let r_au = ScalarField::<Dimensionless>::new("R_au");
        let r_au_face = ScalarField::<Dimensionless>::new("R_au_face");

        let mut velocity = simulation.create_cell_field(&mesh, velocity_field);
        let mut divergence = simulation.create_cell_field(&mesh, divergence);
        let mut velocity_correction = simulation.create_cell_field(&mesh, velocity_correction_field);
        let mut pressure = simulation.create_cell_field(&mesh, pressure_field);
        let mut pressure_correction = simulation.create_cell_field(&mesh, pressure_correction_field);
        let mut grad_p = simulation.create_cell_field(&mesh, grad_p_field);
        let mut grad_p_t = simulation.create_cell_field(&mesh, VectorField2::new("grad p T"));

        let mut velocity_face = simulation.create_face_field(&mesh, velocity_face);
        let mut flux = simulation.create_face_field(&mesh, flux_field);

        let mut r_au = simulation.create_cell_field(&mesh, r_au);
        let mut r_au_face = simulation.create_face_field(&mesh, r_au_face);

        simulation.add_boundary_conditions(
            &mesh, 
            &mut velocity, 
            vec![
                ("Left boundary", Condition::FixedValue(SVector::<f32, 2>::new(0.0, 0.0))),
                ("Right boundary", Condition::FixedValue(SVector::<f32, 2>::new(0.0, 0.0))),
                /*("Top boundary", Condition::FixedFuncValue(Arc::new(|pos| {
                    let x_vel = 
                    if pos.x < BOUNDARY_THICKNESS {
                        (PI * pos.x / (2.0 * BOUNDARY_THICKNESS)).sin().powf(2.0)
                    } else if pos.x < 1.0 - BOUNDARY_THICKNESS {
                        1.0
                    } else {
                        (PI * pos.x / (2.0 * BOUNDARY_THICKNESS)).sin().powf(2.0)
                    };
                    SVector::<f32, 2>::new(x_vel, 0.0)
                }))),*/
                ("Top boundary", Condition::FixedValue(SVector::<f32, 2>::new(1.0, 0.0))),
                ("Bottom boundary", Condition::FixedValue(SVector::<f32, 2>::new(0.0, 0.0)))
            ]
        );

        simulation.add_boundary_conditions(
            &mesh, 
            &mut pressure, 
            vec![
                ("Left boundary", Condition::ZeroGradient),
                ("Right boundary", Condition::ZeroGradient),
                ("Top boundary", Condition::ZeroGradient),
                ("Bottom boundary", Condition::ZeroGradient)
            ]
        );

        simulation.add_boundary_conditions(
            &mesh, 
            &mut pressure_correction, 
            vec![
                ("Left boundary", Condition::ZeroGradient),
                ("Right boundary", Condition::ZeroGradient),
                ("Top boundary", Condition::ZeroGradient),
                ("Bottom boundary", Condition::FixedFuncValue(Arc::new(|_| scalar!(0.0))))
            ]
        );

        simulation.add_boundary_conditions(
            &mesh,
            &mut r_au,
            vec![
                ("Left boundary", Condition::ZeroGradient),
                ("Right boundary", Condition::ZeroGradient),
                ("Top boundary", Condition::ZeroGradient),
                ("Bottom boundary", Condition::ZeroGradient),
            ]
        );

        for i in 0..100 {
            simulation.update_boundary_conditions(&mesh, &mut velocity);

            simulation.gradient(&packed, &pressure, &mut grad_p);
            simulation.transpose(&grad_p, &mut grad_p_t);
            
            let mut momentum_matrix = simulation.create_matrix(&mesh);
            simulation.add_implicit_diffusion(&packed, &velocity, nu, &mut momentum_matrix);
            simulation.add_implicit_convection(&packed, &flux, &velocity, &mut momentum_matrix);
            simulation.add_implicit_ddt(&packed, &velocity, dt, &mut momentum_matrix);
            simulation.add_source(&mesh, &grad_p_t, -1.0, &mut momentum_matrix);

            simulation.reciprocal(&momentum_matrix, &mut r_au);
            simulation.update_boundary_conditions(&mesh, &mut r_au);
            simulation.interpolate_to_faces(&packed, &r_au, &mut r_au_face);

            let momentum_report = simulation.solve(&solver, &momentum_matrix, &mut velocity);

            simulation.interpolate_to_faces(&packed, &velocity, &mut velocity_face);
            simulation.face_flux(&mesh, &velocity_face, &mut flux);

            simulation.update_boundary_conditions(&mesh, &mut velocity);
            
            let mut pressure_matrix = simulation.create_matrix(&mesh);
            simulation.add_implicit_diffusion_field_factor(&packed, &pressure_correction, &r_au_face, &mut pressure_matrix);
            simulation.add_div_source(&mesh, &flux, -1.0, &mut pressure_matrix);

            let pressure_report = simulation.solve(&cg, &pressure_matrix, &mut pressure_correction);

            simulation.update_boundary_conditions(&mesh, &mut pressure_correction);

            simulation.gradient(&packed, &pressure_correction, &mut grad_p);
            simulation.transpose(&grad_p, &mut grad_p_t);
            simulation.mul_elementwise(&grad_p_t, &r_au, &mut velocity_correction);
            simulation.update_boundary_conditions(&mesh, &mut velocity);
            simulation.axpy(&mut velocity, &velocity_correction, -1.0);

            simulation.update_boundary_conditions(&mesh, &mut velocity);

            let flux_corr = flux.storage.get_values().to_vec();

            let div_before = max_flux_divergence(
                &mesh,
                &flux_corr
            );

            simulation.correct_face_flux(
                &mesh,
                &pressure_correction,
                &r_au_face,
                &mut flux
            );

            let flux_corr = flux.storage.get_values().to_vec();

            let div_after = max_flux_divergence(
                &mesh,
                &flux_corr
            );


            simulation.axpy(&mut pressure, &pressure_correction, 1.0);
            simulation.update_boundary_conditions(&mesh, &mut pressure);

            simulation.interpolate_to_faces(&packed, &velocity, &mut velocity_face);
            simulation.divergence(&packed, &velocity_face, &mut divergence);

            anyhow::ensure!(
                momentum_report.converged,
                "Momentum solver did not converge! Report: {}",
                momentum_report
            );

            anyhow::ensure!(
                pressure_report.converged,
                "Pressure solver did not converge! Report: {}",
                pressure_report
            );

            if i % 10 == 0 && PLOT_SOLUTIONS {
                let n = 40;
                plotting::plot_vector(
                    &velocity.storage.get_values().iter().map(|m| [m.x, m.y]).collect::<Vec<[f32; 2]>>(), 
                    n, n,
                    &format!("../logs/{}/velocity_{i}.png", function_name!())
                ).unwrap();

                plotting::plot_scalar(
                    &pressure.storage.get_values().iter().map(|m| m.to_scalar()).collect::<Vec<f32>>(), 
                    n, n,
                    &format!("../logs/{}/pressure_{i}.png", function_name!())
                ).unwrap();

                plotting::plot_vector(
                    &velocity_correction.storage.get_values().iter().map(|m| [m.x, m.y]).collect::<Vec<[f32; 2]>>(), 
                    n, n,
                    &format!("../logs/{}/vcorr_{i}.png", function_name!())
                ).unwrap();

                plotting::plot_scalar(
                    &divergence.storage.get_values().iter().map(|m| m.to_scalar()).collect::<Vec<f32>>(), 
                    n, n,
                    &format!("../logs/{}/divergence_{i}.png", function_name!())
                ).unwrap();

                plotting::plot_scalar(
                    &pressure_correction.storage.get_values().iter().map(|m| m.to_scalar()).collect::<Vec<f32>>(), 
                    n, n,
                    &format!("../logs/{}/pcorr_{i}.png", function_name!())
                ).unwrap();
            }

            if div_after > 0.1 {
                tracing::warn!("Large divergence (it. {}): {}", i, div_after);
            }

            /*anyhow::ensure!(
                div_after < div_before,
                "Divergence not removed: {} -> {}",
                div_before, div_after
            );*/
        }

        Ok(())
    })
}