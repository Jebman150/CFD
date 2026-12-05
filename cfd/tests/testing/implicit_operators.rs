use std::sync::Arc;

use function_name::named;
use nalgebra::SMatrix;
use rstest::rstest;
use cfd::*;
use math::*;

use crate::common::*;

#[named]
#[rstest]
fn test_1d_diffusion_operator_creation_cpu(mut simulation: Simulation<CPUBackend>, mesh_1d: Mesh<1>) -> anyhow::Result<()> {
    with_test_tracing(function_name!(), || {
        let packed = PackedMesh::from_mesh(&simulation.backend, &mesh_1d);

        let phi = ScalarField::<Dimensionless, R1>::new("phi");
        let nu = 2.0;
        let dt = 0.01;

        let mut phi = simulation.create_cell_field(
            &mesh_1d, 
            phi
        );

        simulation.fill(&mut phi, scalar!(3.0));

        add_1d_boundary_conditions(
            &mesh_1d, 
            &mut simulation, 
            &mut phi, 
            Arc::new(|_| scalar!(3.0))
        );
        
        let mut matrix = simulation.create_matrix(&mesh_1d);

        simulation.add_implicit_diffusion(&packed, &phi, nu, &mut matrix);
        simulation.add_implicit_ddt(&packed, &phi, dt, &mut matrix);

        let tol = 1e-4;

        println!("Transient diffusion matrix: {}", matrix);

        /*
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
                    "Inexpected source value {} at index {}",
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
        */

        let mut result = simulation.create_cell_field(
            &mesh_1d, 
            ScalarField::<Dimensionless, R1>::new("result")
        );
        
        simulation.matvec(&matrix, &phi, &mut result);

        for (r, e) in result.storage.get_values().iter().zip(matrix.source.get_values().iter()) {
            anyhow::ensure!(
                (r - e).abs().norm() < tol,
                "Inexpected result value {} expected {}",
                r,
                e
            );
        }

        Ok(())
    })
}

#[named]
#[rstest]
fn test_1d_convection_operator_creation_cpu(mut simulation: Simulation<CPUBackend>, mesh_1d: Mesh<1>) -> anyhow::Result<()> {
    with_test_tracing(function_name!(), || {
        let packed = PackedMesh::from_mesh(&simulation.backend, &mesh_1d);
        
        let v = ScalarField::<Velocity, R1>::new("v");
        let flux = div(v.expr()).create_field("flux");
        let phi = ScalarField::<Dimensionless, R1>::new("phi");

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
        simulation.fill(&mut phi, scalar!(5.0));

        simulation.add_boundary_conditions(
            &mesh_1d, 
            &mut phi, 
            vec![
                ("Left boundary", Condition::FixedFuncValue(Arc::new(|_| scalar!(5.0)))),
                ("Right boundary", Condition::ZeroGradient)
            ]
        );
        
        let mut matrix = simulation.create_matrix(&mesh_1d);

        simulation.add_implicit_convection(&packed, &flux, &phi, &mut matrix);

        let tol = 1e-4;

        println!("Convection matrix: {}", matrix);

        /*
        for (i, v) in matrix.diagonal.get_values().iter().enumerate() {
            anyhow::ensure!(
                (v - 3.0).abs() < tol,
                "Inexpected diagonal value {} at index {}",
                v,
                i
            );
        }
        for (i, v) in matrix.upper.get_values().iter().enumerate() {
            anyhow::ensure!(
                (v - 0.0).abs() < tol,
                "Inexpected upper value {} at index {}",
                v,
                i
            );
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
                    (v - -3.0).abs() < tol,
                    "Inexpected lower value {} at index {}",
                    v,
                    i
                );
            }
        }
        for (i, v) in matrix.source.get_values().iter().enumerate() {
            if i == 0 {
                anyhow::ensure!(
                    (v - scalar!(15.0)).abs().norm() < tol,
                    "Inexpected source value {} at index {}",
                    v,
                    i
                );
            } else {
                anyhow::ensure!(
                    (v - scalar!(0.0)).abs().norm() < tol,
                    "Inexpected source value {} at index {}",
                    v,
                    i
                );
            }
        }
        */

        let mut result = simulation.create_cell_field(
            &mesh_1d, 
            ScalarField::<Dimensionless, R1>::new("result")
        );
        
        simulation.matvec(&matrix, &phi, &mut result);

        for (r, e) in result.storage.get_values().iter().zip(matrix.source.get_values().iter()) {
            anyhow::ensure!(
                (r - e).abs().norm() < tol,
                "Inexpected result value {} expected {}",
                r,
                e
            );
        }

        Ok(())
    })
}

#[named]
#[rstest]
fn test_1d_pressure_matrix_creation_cpu(mut simulation: Simulation<CPUBackend>, mesh_1d: Mesh<1>) -> anyhow::Result<()> {
    with_test_tracing(function_name!(), || {
        let packed = PackedMesh::from_mesh(&simulation.backend, &mesh_1d);

        let r_au = 1.0;
        let flux = ScalarField::<Dimensionless, R1>::new("flux");

        let mut flux = simulation.create_face_field(
            &mesh_1d, 
            flux
        );

        let mut pressure_correction = simulation.create_cell_field(
            &mesh_1d,
            ScalarField::<Pressure, R1>::new("Pcorr")
        );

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

        simulation.add_boundary_conditions(
            &mesh_1d, 
            &mut pressure_correction, 
            vec![
                ("Left boundary", Condition::FixedFuncValue(Arc::new(|_| scalar!(0.0)))),
                ("Right boundary", Condition::ZeroGradient)
            ]
        );
        
        let mut matrix = simulation.create_matrix(&mesh_1d);

        simulation.add_implicit_diffusion(&packed, &pressure_correction, r_au, &mut matrix);
        simulation.add_div_source(&mesh_1d, &flux, -1.0, &mut matrix);

        let tol = 1e-4;

        println!("Pressure matrix: {}", matrix);

        /*
        for (i, v) in matrix.diagonal.get_values().iter().enumerate() {
            if i == 9 {
                anyhow::ensure!(
                    (v - 10.0).abs() < tol,
                    "Inexpected diagonal value {} at index {}",
                    v,
                    i
                );
            } else {
                anyhow::ensure!(
                    (v - 20.0).abs() < tol,
                    "Inexpected diagonal value {} at index {}",
                    v,
                    i
                );
            }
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
                    (v - -10.0).abs() < tol,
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
                    (v - -10.0).abs() < tol,
                    "Inexpected lower value {} at index {}",
                    v,
                    i
                );
            }
        }
        for (i, v) in matrix.source.get_values().iter().enumerate() {
            if i < 5 {
                anyhow::ensure!(
                    (v - scalar!(-0.2)).abs().norm() < tol,
                    "Inexpected source value {} at index {}",
                    v,
                    i
                );
            } else {
                anyhow::ensure!(
                    (v - scalar!(0.2)).abs().norm() < tol,
                    "Inexpected source value {} at index {}",
                    v,
                    i
                );
            }
        }
        */

        let mut result = simulation.create_cell_field(
            &mesh_1d, 
            ScalarField::new("result")
        );
        
        simulation.matvec(&matrix, &pressure_correction, &mut result);

        for (i, (r, e)) in result.storage.get_values().iter().zip(matrix.source.get_values().iter()).enumerate() {
            if i == 0 || i == 4 || i == 5 || i == 9 {
                // Discontinuous solution at these cells
                continue;
            }
            anyhow::ensure!(
                (r - e).abs().norm() < tol,
                "Inexpected result value {} expected {}",
                r,
                e
            );
        }

        Ok(())
    })
}