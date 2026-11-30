use std::{f32::consts::PI, sync::Arc};

use nalgebra::{SMatrix, SVector};
use rstest::{fixture, rstest};
use cfd::*;
use math::*;

use crate::assertions;

#[fixture]
fn simulation() -> Simulation<CPUBackend> {
    let backend = CPUBackend {};
    Simulation::new(backend)
}

#[fixture]
fn mesh_1d() -> Mesh<1> {
    Mesh::uniform_1d(0.0, 1.0, 10)
}

#[fixture]
fn mesh() -> Mesh<2> {
    Mesh::uniform_2d([0.0, 1.0], [0.0, 1.0], 40)
}

fn add_2d_boundary_conditions<T: TensorValue, SID, A, Func: Fn(SMatrix<f32, 2, 1>) -> T::Storage + Send + Sync + 'static>(
    mesh: &Mesh<2>,
    simulation: &mut Simulation<CPUBackend>,
    field: &mut FieldInstance<CPUBackend, R2, T, SID, 2, A>,
    func: Arc<Func>,
) {
    simulation.add_boundary_conditions(
        mesh,
        field,
        vec![
            ("Left boundary", Condition::FixedFuncValue(func.clone())),
            ("Right boundary", Condition::FixedFuncValue(func.clone())),
            ("Top boundary", Condition::FixedFuncValue(func.clone())),
            ("Bottom boundary", Condition::FixedFuncValue(func)),
        ],
    );
}

#[rstest]
fn test_1d_gradient_cpu(mut simulation: Simulation<CPUBackend>, mesh_1d: Mesh<1>) -> anyhow::Result<()> {
    let phi = ScalarField::<Dimensionless, R1>::new("phi");
    let grad_phi = grad(phi.expr()).create_field("grad_phi");

    let mut phi = simulation.create_cell_field(
        &mesh_1d, 
        phi
    );

    simulation.add_boundary_conditions(
        &mesh_1d,
        &mut phi,
        vec![
            ("Left boundary", Condition::FixedValue(scalar!(0.0))),
            ("Right boundary", Condition::FixedValue(scalar!(1.0)))
        ]
    );

    let mut grad_phi = simulation.create_cell_field(
        &mesh_1d, 
        grad_phi
    );

    simulation.fill_func(&mesh_1d, &mut phi, |pos| pos);
    simulation.gradient(&mesh_1d, &phi, &mut grad_phi);

    assertions::assert_field_close_val(
        grad_phi.storage.get_values(), 
        &scalar!(1.0), 
        1e-5, 
        |a, b| a.metric_distance(b)
    )?;

    Ok(())
}

#[rstest]
fn test_2d_gradient_cpu(mut simulation: Simulation<CPUBackend>, mesh: Mesh<2>) -> anyhow::Result<()> {
    let phi = ScalarField::<Dimensionless>::new("phi");
    let exact = VectorField2T::<Dimensionless>::new("exact_solution");
    let grad_phi = grad(phi.expr()).create_field("grad_phi");

    let mut phi = simulation.create_cell_field(
        &mesh, 
        phi
    );

    add_2d_boundary_conditions(&mesh, &mut simulation, &mut phi, Arc::new(|_| scalar!(0.0)));

    let mut exact = simulation.create_cell_field(
        &mesh, 
        exact
    );

    let mut grad_phi = simulation.create_cell_field(
        &mesh, 
        grad_phi
    );

    simulation.fill_func(&mesh, &mut exact, |pos| SMatrix::<f32,1,  2>::new(PI * (PI*pos.x).cos() * (PI*pos.y).sin(), PI * (PI*pos.x).sin() * (PI*pos.y).cos()));
    simulation.fill_func(&mesh, &mut phi, |pos| SMatrix::<f32, 1, 1>::new((PI * pos.x).sin() * (PI * pos.y).sin()));
    simulation.gradient(&mesh, &phi, &mut grad_phi);

    // TODO: Ensure second order convergence for mesh subdivisions -> large

    assertions::assert_fields_close(
        grad_phi.storage.get_values(), 
        exact.storage.get_values(), 
        1e-2, 
        |a, b| a.metric_distance(b)
    )?;
    
    Ok(())
}

#[rstest]
fn test_1d_interpolation_cpu(mut simulation: Simulation<CPUBackend>, mesh_1d: Mesh<1>) -> anyhow::Result<()> {
    let phi = ScalarField::<Dimensionless, R1>::new("phi");
    let face_phi = ScalarField::<Dimensionless, R1>::new("face_phi");
    let exact = ScalarField::<Dimensionless, R1>::new("exact");

    let mut phi = simulation.create_cell_field(
        &mesh_1d, 
        phi
    );

    simulation.add_boundary_conditions(
        &mesh_1d,
        &mut phi,
        vec![
            ("Left boundary", Condition::FixedValue(scalar!(0.0))),
            ("Right boundary", Condition::FixedValue(scalar!(1.0)))
        ]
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
    simulation.interpolate_to_faces(&mesh_1d, &phi, &mut face_phi);

    assertions::assert_fields_close(
        face_phi.storage.get_values(), 
        exact.storage.get_values(), 
        1e-2, 
        |a, b| a.metric_distance(b)
    )?;
    
    Ok(())
}

#[rstest]
fn test_2d_interpolation_cpu(mut simulation: Simulation<CPUBackend>, mesh: Mesh<2>) -> anyhow::Result<()> {
    let phi = ScalarField::<Dimensionless>::new("phi");
    let face_phi = ScalarField::<Dimensionless>::new("face_phi");
    let exact = ScalarField::<Dimensionless>::new("exact");

    let mut phi = simulation.create_cell_field(
        &mesh, 
        phi
    );

    add_2d_boundary_conditions(&mesh, &mut simulation, &mut phi, Arc::new(|pos: SMatrix<f32, 2, 1>| scalar!(2.0*pos.x - 3.0 * pos.y + 1.0)));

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
    simulation.interpolate_to_faces(&mesh, &phi, &mut face_phi);

    assertions::assert_fields_close(
        face_phi.storage.get_values(), 
        exact.storage.get_values(), 
        1e-4, 
        |a, b| a.metric_distance(b)
    )?;

    Ok(())
}

#[rstest]
#[case(|_| SVector::<f32, 2>::new(2.0, 3.0), |_| scalar!(0.0))]
#[case(|pos| pos, |_| scalar!(2.0))]
fn test_2d_divergence_cpu(
    mut simulation: Simulation<CPUBackend>,
    mesh: Mesh<2>,
    #[case] init_values: fn(SMatrix<f32, 2, 1>) -> SVector<f32, 2>,
    #[case] expected: fn(SMatrix<f32, 2, 1>) -> SMatrix<f32, 1, 1>,
) -> anyhow::Result<()> {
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
    simulation.divergence(&mesh, &u, &mut div_u);
    
    assertions::assert_fields_close(
        div_u.storage.get_values(), 
        exact.storage.get_values(), 
        1e-5, 
        |a, b| a.metric_distance(b)
    )?;
    Ok(())
}

#[rstest]
#[case(|pos: SVector<f32, 2>| scalar!(pos.x + pos.y), |_| scalar!(0.0))]
#[case(|pos: SVector<f32, 2>| scalar!(pos.x * pos.x + pos.y * pos.y), |_| scalar!(4.0))]
fn test_2d_laplacian_zero_cpu(
    mut simulation: Simulation<CPUBackend>,
    mesh: Mesh<2>,
    #[case] init_values: fn(SMatrix<f32, 2, 1>) -> SMatrix<f32, 1, 1>,
    #[case] expected: fn(SMatrix<f32, 2, 1>) -> SMatrix<f32, 1, 1>,
) -> anyhow::Result<()> {
    let phi = ScalarField::<Dimensionless>::new("phi");
    let lap_phi = laplacian(phi.expr()).create_field("Laplacian u");
    let exact = ScalarField::<Dimensionless>::new("exact");

    let mut phi = simulation.create_cell_field(
        &mesh, 
        phi
    );

    let func = Arc::new(init_values);
    add_2d_boundary_conditions(&mesh, &mut simulation, &mut phi, func.clone());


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
    simulation.laplacian(&mesh, &phi, &mut lap_phi);

    
    assertions::assert_fields_close(
        lap_phi.storage.get_values(), 
        exact.storage.get_values(), 
        1e-5, 
        |a, b| a.metric_distance(b)
    )?;
    Ok(())
}