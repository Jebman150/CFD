use std::{f32::consts::PI, sync::Arc};

use function_name::named;
use nalgebra::{SMatrix, SVector};
use rstest::rstest;
use cfd::*;
use math::*;

use crate::assertions;
use crate::common::*;

#[named]
#[rstest]
fn test_1d_gradient_cpu(mut simulation: Simulation<CPUBackend>, mesh_1d: Mesh<1>) -> anyhow::Result<()> {
    with_test_tracing(function_name!(), || {
        let packed = PackedMesh::from_mesh(&simulation.backend, &mesh_1d);

        let phi = ScalarField::<Dimensionless, R1>::new("phi");
        let grad_phi = grad(phi.expr()).create_field("grad_phi");

        let mut phi = simulation.create_cell_field(
            &mesh_1d, 
            phi
        );

        let mut grad_phi = simulation.create_cell_field(
            &mesh_1d, 
            grad_phi
        );

        simulation.fill_func(&mesh_1d, &mut phi, |pos| pos);

        add_1d_boundary_conditions(&mesh_1d, &mut simulation, &mut phi, Arc::new(|pos: SMatrix<f32, 1, 1>| scalar!(pos.x)));

        simulation.gradient(&packed, &phi, &mut grad_phi);

        assertions::assert_field_close_val(
            grad_phi.storage.get_values(), 
            &scalar!(1.0), 
            1e-5, 
            |a, b| a.metric_distance(b)
        )?;

        Ok(())
    })
}

#[named]
#[rstest]
fn test_2d_gradient_cpu(mut simulation: Simulation<CPUBackend>, mesh: Mesh<2>) -> anyhow::Result<()> {
    with_test_tracing(function_name!(), || {
        let packed = PackedMesh::from_mesh(&simulation.backend, &mesh);

        let phi = ScalarField::<Dimensionless>::new("phi");
        let exact = VectorField2T::<Dimensionless>::new("exact_solution");
        let grad_phi = grad(phi.expr()).create_field("grad_phi");

        let mut phi = simulation.create_cell_field(
            &mesh, 
            phi
        );

        add_2d_boundary_conditions(&mesh, &mut simulation, &mut phi, Arc::new(|pos: SMatrix<f32, 2, 1>| scalar!((PI * pos.x).sin() * (PI * pos.y).sin())));

        let mut exact = simulation.create_cell_field(
            &mesh, 
            exact
        );

        let mut grad_phi = simulation.create_cell_field(
            &mesh, 
            grad_phi
        );

        simulation.fill_func(&mesh, &mut exact, |pos| SMatrix::<f32,1,  2>::new(PI * (PI*pos.x).cos() * (PI*pos.y).sin(), PI * (PI*pos.x).sin() * (PI*pos.y).cos()));
        simulation.fill_func(&mesh, &mut phi, |pos| scalar!((PI * pos.x).sin() * (PI * pos.y).sin()));
        simulation.update_boundary_conditions(&mesh, &mut phi);
        simulation.gradient(&packed, &phi, &mut grad_phi);

        // TODO: Ensure second order convergence for mesh subdivisions -> large

        assertions::assert_fields_close(
            grad_phi.storage.get_values(), 
            exact.storage.get_values(), 
            1e-2, 
            |a| a.norm()
        )?;
        
        Ok(())
    })
}

#[named]
#[rstest]
fn test_1d_interpolation_cpu(mut simulation: Simulation<CPUBackend>, mesh_1d: Mesh<1>) -> anyhow::Result<()> {
    with_test_tracing(function_name!(), || {
        let packed = PackedMesh::from_mesh(&simulation.backend, &mesh_1d);

        let phi = ScalarField::<Dimensionless, R1>::new("phi");
        let face_phi = ScalarField::<Dimensionless, R1>::new("face_phi");
        let exact = ScalarField::<Dimensionless, R1>::new("exact");

        let mut phi = simulation.create_cell_field(
            &mesh_1d, 
            phi
        );

        let mut exact = simulation.create_face_field(
            &mesh_1d, 
            exact
        );

        let mut face_phi = simulation.create_face_field(
            &mesh_1d, 
            face_phi
        );

        simulation.fill_func(&mesh_1d, &mut phi, |pos| pos);
        simulation.fill_func(&mesh_1d, &mut exact, |pos| pos);

        
        add_1d_boundary_conditions(&mesh_1d, &mut simulation, &mut phi, Arc::new(|pos: SMatrix<f32, 1, 1>| scalar!(pos.x)));

        simulation.interpolate_to_faces(&packed, &phi, &mut face_phi);

        assertions::assert_fields_close(
            face_phi.storage.get_values(), 
            exact.storage.get_values(), 
            1e-2, 
            |a| a.norm()
        )?;
        
        Ok(())
    })
}

#[named]
#[rstest]
fn test_2d_interpolation_cpu(mut simulation: Simulation<CPUBackend>, mesh: Mesh<2>) -> anyhow::Result<()> {
    with_test_tracing(function_name!(), || {
        let packed = PackedMesh::from_mesh(&simulation.backend, &mesh);

        let phi = ScalarField::<Dimensionless>::new("phi");
        let face_phi = ScalarField::<Dimensionless>::new("face_phi");
        let exact = ScalarField::<Dimensionless>::new("exact");

        let mut phi = simulation.create_cell_field(
            &mesh, 
            phi
        );

        let mut exact = simulation.create_face_field(
            &mesh, 
            exact
        );

        let mut face_phi = simulation.create_face_field(
            &mesh, 
            face_phi
        );

        simulation.fill_func(&mesh, &mut phi, |pos| scalar!(2.0*pos.x - 3.0 * pos.y + 1.0));
        simulation.fill_func(&mesh, &mut exact, |pos| scalar!(2.0*pos.x - 3.0 * pos.y + 1.0));

        add_2d_boundary_conditions(&mesh, &mut simulation, &mut phi, Arc::new(|pos: SMatrix<f32, 2, 1>| scalar!(2.0*pos.x - 3.0 * pos.y + 1.0)));

        simulation.interpolate_to_faces(&packed, &phi, &mut face_phi);

        assertions::assert_fields_close(
            face_phi.storage.get_values(), 
            exact.storage.get_values(), 
            1e-4, 
            |a| a.norm()
        )?;

        Ok(())
    })
}

#[named]
#[rstest]
#[case(|_| SVector::<f32, 2>::new(2.0, 3.0), |_| scalar!(0.0))]
#[case(|pos| pos, |_| scalar!(2.0))]
fn test_2d_divergence_cpu(
    mut simulation: Simulation<CPUBackend>,
    mesh: Mesh<2>,
    #[case] init_values: fn(SMatrix<f32, 2, 1>) -> SVector<f32, 2>,
    #[case] expected: fn(SMatrix<f32, 2, 1>) -> SMatrix<f32, 1, 1>,
) -> anyhow::Result<()> {
    with_test_tracing(function_name!(), || {
        let packed = PackedMesh::from_mesh(&simulation.backend, &mesh);

        let u = VectorField2::<Dimensionless>::new("Vector field u");
        let div_u = div(u.expr()).create_field("Divergence u");
        let exact = ScalarField::<Dimensionless>::new("exact");

        let mut u = simulation.create_face_field(
            &mesh, 
            u
        );

        let mut exact = simulation.create_cell_field(
            &mesh, 
            exact
        );

        let mut div_u = simulation.create_cell_field(
            &mesh, 
            div_u
        );

        simulation.fill_func(&mesh, &mut u, init_values);
        simulation.fill_func(&mesh, &mut exact, expected);
        simulation.divergence(&packed, &u, &mut div_u);
        
        assertions::assert_fields_close(
            div_u.storage.get_values(), 
            exact.storage.get_values(), 
            1e-5, 
            |a| a.norm()
        )?;
        Ok(())
    })
}

#[named]
#[rstest]
#[case(|pos: SVector<f32, 2>| scalar!(pos.x + pos.y), |_| scalar!(0.0))]
#[case(|pos: SVector<f32, 2>| scalar!(pos.x * pos.x + pos.y * pos.y), |_| scalar!(4.0))]
fn test_2d_laplacian_cpu(
    mut simulation: Simulation<CPUBackend>,
    mesh: Mesh<2>,
    #[case] init_values: fn(SMatrix<f32, 2, 1>) -> SMatrix<f32, 1, 1>,
    #[case] expected: fn(SMatrix<f32, 2, 1>) -> SMatrix<f32, 1, 1>,
) -> anyhow::Result<()> {
    with_test_tracing(function_name!(), || {
        let packed = PackedMesh::from_mesh(&simulation.backend, &mesh);

        let phi = ScalarField::<Dimensionless>::new("phi");
        let lap_phi = laplacian(phi.expr()).create_field("Laplacian u");
        let exact = ScalarField::<Dimensionless>::new("exact");

        let mut phi = simulation.create_cell_field(
            &mesh, 
            phi
        );

        let func = Arc::new(init_values);

        let mut exact = simulation.create_cell_field(
            &mesh, 
            exact
        );

        let mut lap_phi = simulation.create_cell_field(
            &mesh, 
            lap_phi
        );

        simulation.fill_func(&mesh, &mut phi, func.as_ref());
        simulation.fill_func(&mesh, &mut exact, expected);

        add_2d_boundary_conditions(&mesh, &mut simulation, &mut phi, func.clone());

        simulation.laplacian(&packed, &phi, &mut lap_phi);
        
        assertions::assert_fields_close(
            lap_phi.storage.get_values(), 
            exact.storage.get_values(), 
            1e-3, 
            |a| a.norm()
        )?;
        Ok(())
    })
}

#[named]
#[rstest]
fn test_2d_face_flux_cpu(
    mut simulation: Simulation<CPUBackend>,
    mesh: Mesh<2>,
) -> anyhow::Result<()> {
    with_test_tracing(function_name!(), || {
        let v = VectorField2::<Velocity>::new("Velocity");
        let flux = div(v.expr()).create_field("Flux");
        
        let mut v = simulation.create_face_field(
            &mesh,
            v
        );

        let mut flux = simulation.create_face_field(
            &mesh,
            flux
        );

        simulation.fill(&mut v, SVector::<f32, 2>::new(2.0, 2.0));
        simulation.face_flux(&mesh, &v, &mut flux);

        let face_area = mesh.face_geometries[0].area;
        let expected = scalar!(2.0 * face_area);

        for face_idx in 0..mesh.faces.len() {
            let Some(_) = mesh.faces[face_idx].neighbour else {
                continue;
            };
            let result = flux.storage.get_values()[face_idx];
            let error = result.metric_distance(&expected);

            anyhow::ensure!(
                error < 1e-2,
                "Unexpected value {:?} at index {}: expected {:?}, distance {}",
                result,
                face_idx,
                expected,
                error
            );
        }

        Ok(())
    })
}

#[named]
#[rstest]
#[case(
    |pos: SMatrix<f32, 1, 1>| scalar!(2.0 * pos.x),
    |_pos: SMatrix<f32, 1, 1>| scalar!(0.5),
    |_pos: SMatrix<f32, 1, 1>| scalar!(3.0),
    |_pos: SMatrix<f32, 1, 1>| scalar!(2.0),
    |_pos: SMatrix<f32, 1, 1>| scalar!(2.0),
)]
#[case(
    |pos: SMatrix<f32, 1, 1>| scalar!(pos.x * pos.x),
    |_pos: SMatrix<f32, 1, 1>| scalar!(1.0),
    |_pos: SMatrix<f32, 1, 1>| scalar!(0.0),
    |pos: SMatrix<f32, 1, 1>| scalar!(2.0 * pos.x),
    |pos: SMatrix<f32, 1, 1>| scalar!(-2.0*pos.x),
)]

#[case(
    |pos: SMatrix<f32, 1, 1>| scalar!(2.0 * pos.x),
    |pos: SMatrix<f32, 1, 1>| scalar!(1.0 + pos.x),
    |_pos: SMatrix<f32, 1, 1>| scalar!(5.0),
    |_pos: SMatrix<f32, 1, 1>| scalar!(2.0),
    |pos: SMatrix<f32, 1, 1>| scalar!(3.0-2.0*pos.x),
)]
fn test_1d_velocity_update_cpu(
    mut simulation: Simulation<CPUBackend>,
    mesh_1d: Mesh<1>,
    #[case] correction_values: fn(SMatrix<f32, 1, 1>) -> SMatrix<f32, 1, 1>,
    #[case] r_au_values: fn(SMatrix<f32, 1, 1>) -> SMatrix<f32, 1, 1>,
    #[case] velocity_input: fn(SMatrix<f32, 1, 1>) -> SMatrix<f32, 1, 1>,
    #[case] expected_grad_p: fn(SMatrix<f32, 1, 1>) -> SMatrix<f32, 1, 1>,
    #[case] expected_vel: fn(SMatrix<f32, 1, 1>) -> SMatrix<f32, 1, 1>,
) -> anyhow::Result<()> {
    with_test_tracing(function_name!(), || {
        let packed = PackedMesh::from_mesh(&simulation.backend, &mesh_1d);

        let pcorr_field = ScalarField::<Pressure, R1>::new("pcorr");
        let grad_pcorr = grad(pcorr_field.expr()).create_field("grad pcorr");

        let r_au_field = ScalarField::<Dimensionless, R1>::new("R_au");

        let velocity_field = ScalarField::<Velocity, R1>::new("U");

        let mut pressure_correction = simulation.create_cell_field(&mesh_1d, pcorr_field);
        let mut grad_p = simulation.create_cell_field(&mesh_1d, grad_pcorr);
        let mut grad_p_t = simulation.create_cell_field(&mesh_1d, ScalarField::new("grad pcorr transpose"));

        let mut r_au = simulation.create_cell_field(&mesh_1d, r_au_field);

        let mut velocity = simulation.create_cell_field(&mesh_1d, velocity_field);
        let mut velocity_correction = simulation.create_cell_field(&mesh_1d, ScalarField::<Velocity, R1>::new("Ucorr"));

        let mut expected_velocity = simulation.create_cell_field(&mesh_1d, ScalarField::<Velocity, R1>::new("Exact"));
        let mut expected_grad = simulation.create_cell_field(&mesh_1d, ScalarField::<Velocity, R1>::new("Exact"));

        simulation.fill_func(&mesh_1d, &mut pressure_correction, correction_values);
        simulation.fill_func(&mesh_1d, &mut r_au, r_au_values);
        simulation.fill_func(&mesh_1d, &mut velocity, velocity_input);

        simulation.fill_func(&mesh_1d, &mut expected_velocity, expected_vel);
        simulation.fill_func(&mesh_1d, &mut expected_grad, expected_grad_p);

        simulation.add_boundary_conditions(&mesh_1d, &mut pressure_correction, vec![
            ("Left boundary", Condition::FixedFuncValue(Arc::new(correction_values))),
            ("Right boundary", Condition::FixedFuncValue(Arc::new(correction_values))),
        ]);

        simulation.update_boundary_conditions(&mesh_1d, &mut pressure_correction);

        println!("r_au: {:?}", r_au.storage.get_values());

        simulation.gradient(&packed, &pressure_correction, &mut grad_p);
        simulation.transpose(&grad_p, &mut grad_p_t);
        simulation.mul_elementwise(&grad_p_t, &r_au, &mut velocity_correction);
        simulation.axpy(&mut velocity, &velocity_correction, -1.0);

        println!("Velocity: {:.4?}", velocity.storage.get_values());
        println!("Expected: {:.4?}", expected_velocity.storage.get_values());
        
        assertions::assert_fields_close(
            velocity.storage.get_values(), 
            expected_velocity.storage.get_values(), 
            1e-4, 
            |a| a.norm()
        )?;

        Ok(())
    })
}

#[named]
#[rstest]
#[case(
    |pos: SMatrix<f32, 1, 1>| scalar!(2.0 * pos.x),
    |_pos: SMatrix<f32, 1, 1>| scalar!(0.5),
    |_pos: SMatrix<f32, 1, 1>| scalar!(1.0),
    |_pos: SMatrix<f32, 1, 1>| scalar!(0.0),
)]
#[case(
    |pos: SMatrix<f32, 1, 1>| scalar!(2.0 * pos.x),
    |pos: SMatrix<f32, 1, 1>| scalar!(1.0 + pos.x),
    |pos: SMatrix<f32, 1, 1>| scalar!(2.0 * (1.0 + pos.x)),
    |_pos: SMatrix<f32, 1, 1>| scalar!(0.0),
)]
#[case(
    |pos: SMatrix<f32, 1, 1>| scalar!(pos.x * pos.x),
    |_pos: SMatrix<f32, 1, 1>| scalar!(1.0),
    |_pos: SMatrix<f32, 1, 1>| scalar!(3.0),
    |pos: SMatrix<f32, 1, 1>| scalar!(3.0 - 2.0*pos.x),
)]
fn test_1d_flux_update_cpu(
    mut simulation: Simulation<CPUBackend>,
    mesh_1d: Mesh<1>,
    #[case] correction_values: fn(SMatrix<f32, 1, 1>) -> SMatrix<f32, 1, 1>,
    #[case] r_au_f_values: fn(SMatrix<f32, 1, 1>) -> SMatrix<f32, 1, 1>,
    #[case] flux_values: fn(SMatrix<f32, 1, 1>) -> SMatrix<f32, 1, 1>,
    #[case] expected_flux: fn(SMatrix<f32, 1, 1>) -> SMatrix<f32, 1, 1>,
) -> anyhow::Result<()> {
    with_test_tracing(function_name!(), || {
        let pcorr_field = ScalarField::<Pressure, R1>::new("pcorr");

        let r_au_f_field = ScalarField::<Dimensionless, R1>::new("R_au_f");

        let flux_field = ScalarField::<Dimensionless, R1>::new("flux");

        let mut pressure_correction = simulation.create_cell_field(&mesh_1d, pcorr_field);
        let mut r_au_face = simulation.create_face_field(&mesh_1d, r_au_f_field);
        let mut flux = simulation.create_face_field(&mesh_1d, flux_field);

        let mut expected = simulation.create_face_field(&mesh_1d, ScalarField::<Dimensionless, R1>::new("Exact"));

        simulation.add_boundary_conditions(&mesh_1d, &mut pressure_correction, vec![
            ("Left boundary", Condition::FixedFuncValue(Arc::new(correction_values))),
            ("Right boundary", Condition::FixedFuncValue(Arc::new(correction_values))),
        ]);

        simulation.fill_func(&mesh_1d, &mut pressure_correction, correction_values);
        simulation.fill_func(&mesh_1d, &mut r_au_face, r_au_f_values);
        simulation.fill_func(&mesh_1d, &mut flux, flux_values);

        simulation.fill_func(&mesh_1d, &mut expected, expected_flux);


        simulation.correct_face_flux(
            &mesh_1d,
            &pressure_correction,
            &r_au_face,
            &mut flux
        );
        
        assertions::assert_fields_close(
            flux.storage.get_values(), 
            expected.storage.get_values(), 
            1e-4, 
            |a| a.norm()
        )?;

        Ok(())
    })
}