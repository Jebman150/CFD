use nalgebra::SVector;
use rstest::rstest;
use cfd::*;
use math::*;

mod plotting;

mod common;
mod assertions;
mod testing;

mod operations;
mod solver;

#[rstest]
fn test_field_creation_cpu() {
    let mesh = Mesh::uniform_1d(0.0, 1.0, 10);
    let backend = CPUBackend {};

    let mut simulation = Simulation::new(backend);

    let pressure = simulation.create_cell_field(
        &mesh, 
        ScalarField::<Pressure, R1>::new("Pressure"),
    );

    let velocity = simulation.create_cell_field(
        &mesh, 
        VectorField2::<Velocity, R1>::new("Velocity"),
    );

    assert_eq!(pressure.storage.get_values().len(), 10);
    assert_eq!(velocity.storage.get_values().len(), 10);

    assert!(pressure.storage.get_values().iter().all(|p| *p.as_slice() == [0.0]));
    assert!(velocity.storage.get_values().iter().all(|v| *v.as_slice() == [0.0, 0.0]));

    let flux = simulation.create_face_field(
        &mesh,
        ScalarField::<MassFlow, R1>::new("phi"),
    );

    assert_eq!(flux.storage.get_values().len(), 11);
}

#[rstest]
fn test_field_operation_cpu() {
    let mesh = Mesh::uniform_1d(0.0, 1.0, 10);
    let backend = CPUBackend {};

    let mut simulation = Simulation::new(backend);

    let mut a = simulation.create_cell_field(
        &mesh, 
        ScalarField::<Dimensionless, R1>::new("A"),
    );

    let mut b = simulation.create_cell_field(
        &mesh, 
        ScalarField::<Dimensionless, R1>::new("B"),
    );

    let mut output = simulation.create_cell_field(
        &mesh, 
        ScalarField::<Dimensionless, R1>::new("Output"),
    );

    simulation.fill(&mut a, SVector::<f32, 1>::new(1.0));
    simulation.fill(&mut b, SVector::<f32, 1>::new(10.0));
    
    simulation.add(&a, &b, &mut output);
    
    assert!(output.storage.get_values().iter().all(|v| *v.as_slice() == [11.0]));
}
