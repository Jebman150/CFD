use std::f32::consts::PI;

use cfd::*;

use rstest::rstest;

mod plotting;

#[rstest]
fn test_cfd_compilation() -> anyhow::Result<()> {
    let _stdout_subscriber = tracing_subscriber::fmt::init();

    let v = VectorField::new("Velocity");

    let div = v.div();
    let grad = div.grad().persist("Gradient");
    let v_equ = v.ddt().equals(&div.grad());

    let simulation_definition = definition!(
        expressions: [grad],
        equations: []
    );


    let simulation_compiler = SimulationCompiler::new()
        .domain(Domain::new([0.0, 1.0], [0.0, 1.0]))
        .discretization(
            DiscretizationScheme::StaggeredGrid,
            Grid::new(30, 30)
        )
        .time_integrator(
            TimeIntegrator::ForwardEuler
        )
        .device(Device::CPU)
        .log_output("../logs/cfd_compilation_test");

    let mut session = simulation_compiler.compile(simulation_definition)?;
    session.set_vector_field_func("Velocity",
        |x, y| (2.0*PI*x).sin()*(2.0*PI*y).cos(), 
        |x, y| -(2.0*PI*x).cos()*(2.0*PI*y).sin()
    );

    session.execute()?;

    let gradient = session.read_vector_field("Gradient");

    plotting::plot_vector(&gradient, 30, 30, "../logs/cfd_compilation_test/gradient.png").unwrap();

    let vel = session.read_vector_field("Velocity");

    plotting::plot_vector(&vel, 30, 30, "../logs/cfd_compilation_test/velocity.png").unwrap();

    Ok(())
}