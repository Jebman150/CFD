use std::{f32::consts::PI, sync::Arc};

use cfd::*;

use rstest::rstest;

mod plotting;

fn chorin_projection() -> SimulationDefinition {
    let v = VectorField::new("Velocity");
    let p = ScalarField::new("Pressure");
    let nu = 1.0f32;
    let rho = 10.0f32;
    let dt = 0.001f32;

    let convection = -&(&v.grad() * &v.as_expr());
    let diffusion = nu * &v.laplacian();
    let f_explicit = &convection + &diffusion;

    let v_star = &v.as_expr() + &(dt * &f_explicit);
    let pressure_equ = p.laplacian_op().equals((rho/dt) * &v_star.div());

    let projection = v.equals(&(&v_star + &((dt / rho) * &p.grad())));

    definition!(
        expressions: [p.as_expr(), convection.persist("Convection"), v_star],
        equations: [pressure_equ, projection],
        boundary_conditions: [
            p.dirichlet(Boundary::Right, [0.0]).neumann(Boundary::All, [0.0]),
            v.dirichlet(Boundary::Left, [1.0, 0.0]).dirichlet(Boundary::Bottom, [0.0, 0.0]).dirichlet(Boundary::Top, [0.0, 0.0]).neumann(Boundary::Right, [0.0, 0.0])
        ]
    )
}

fn coupled_method() -> SimulationDefinition {
    let v = VectorField::new("Velocity");
    let p = ScalarField::new("Pressure");
    let nu = 1.0f32;
    let rho = 10.0f32;
    let dt = 0.001f32;

    let convection = -&(&v.grad() * &v.as_expr());
    let diffusion = nu * &v.laplacian();
    let f_explicit = &convection + &diffusion;

    let pressure_equ = p.laplacian_op().equals(rho * &convection.div());

    let v_equ = v.ddt().equals(&convection - &((1.0 / rho) * &p.grad()));

    definition!(
        expressions: [p.as_expr(), convection.persist("Convection")],
        equations: [pressure_equ, v_equ],
        boundary_conditions: [
            p.dirichlet(Boundary::Right, [0.0]).neumann(Boundary::All, [0.0]),
            v.dirichlet(Boundary::Left, [1.0, 0.0]).dirichlet(Boundary::Bottom, [0.0, 0.0]).dirichlet(Boundary::Top, [0.0, 0.0]).neumann(Boundary::Right, [0.0, 0.0])
        ]
    )
}

#[rstest]
fn test_cfd_compilation() -> anyhow::Result<()> {
    let _stdout_subscriber = tracing_subscriber::fmt::init();

    let simulation_definition = chorin_projection();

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


    let velocity_initial_readback = session.read_vector_field("Velocity");

    plotting::plot_vector(&velocity_initial_readback, 30, 30, "../logs/cfd_compilation_test/velocity_initial.png").unwrap();
    
    for i in 0..100 {
        session.execute()?;
        if i % 1 == 0 {

            let pressure_readback = session.read_scalar_field("Pressure");
            plotting::plot_scalar(&pressure_readback, 30, 30, &format!("../logs/cfd_compilation_test/pressure_{}.png", i)).unwrap();

            let velocity_update_readback = session.read_vector_field("Velocity");
            plotting::plot_vector(&velocity_update_readback, 30, 30, &format!("../logs/cfd_compilation_test/velocity_{}.png", i)).unwrap();
        }
    }
    
    Ok(())
}

#[rstest]
fn test_gradient() -> anyhow::Result<()> {
    let _stdout_subscriber = tracing_subscriber::fmt::init();
    let scalar_field = ScalarField::new("Scalar");

    let grad = scalar_field.grad();

    let sim_def = definition!(
        expressions: [grad.persist("Gradient")],
        equations: [],
        boundary_conditions: [
            scalar_field.dirichlet_func(Boundary::All, Arc::new(|x, y| [x*x + 3.0*x*y + 2.0*y*y]))
        ]
    );

    let simulation_compiler = SimulationCompiler::new()
        .domain(Domain::new([0.0, 1.0], [0.0, 1.0]))
        .discretization(
            DiscretizationScheme::StaggeredGrid,
            Grid::new(30, 30)
        )
        .device(Device::CPU)
        .log_output("../logs/test_gradient");


    let mut session = simulation_compiler.compile(sim_def)?;


    session.set_scalar_field_func("Scalar", |x, y| x*x + 3.0*x*y + 2.0*y*y);

    session.execute()?;

    let grad_read_back = session.read_vector_field("Gradient");

    plotting::plot_vector(&grad_read_back, 30, 30, "../logs/test_gradient/output.png").unwrap();

    Ok(())
}

#[rstest]
fn test_laplacian() -> anyhow::Result<()> {
    let _stdout_subscriber = tracing_subscriber::fmt::init();
    let scalar_field = ScalarField::new("Scalar");

    let laplacian = scalar_field.laplacian();

    let sim_def = definition!(
        expressions: [laplacian.persist("Laplacian")],
        equations: [],
        boundary_conditions: [
            scalar_field.dirichlet_func(Boundary::All, Arc::new(|x, y| [x*x + 3.0*x*y + 2.0*y*y]))
        ]
    );

    let simulation_compiler = SimulationCompiler::new()
        .domain(Domain::new([0.0, 1.0], [0.0, 1.0]))
        .discretization(
            DiscretizationScheme::StaggeredGrid,
            Grid::new(30, 30)
        )
        .device(Device::CPU)
        .log_output("../logs/test_laplacian");


    let mut session = simulation_compiler.compile(sim_def)?;


    session.set_scalar_field_func("Scalar", |x, y| x*x + 3.0*x*y + 2.0*y*y);

    session.execute()?;

    let lap_read_back = session.read_scalar_field("Laplacian");

    plotting::plot_scalar(&lap_read_back, 30, 30, "../logs/test_laplacian/output.png").unwrap();
    
    Ok(())
}

#[rstest]
fn test_divergence() -> anyhow::Result<()> {
    let _stdout_subscriber = tracing_subscriber::fmt::init();
    let vector_field = VectorField::new("Vector");

    let divergence = vector_field.div();

    let sim_def = definition!(
        expressions: [divergence.persist("Divergence")],
        equations: []
    );

    let simulation_compiler = SimulationCompiler::new()
        .domain(Domain::new([0.0, 1.0], [0.0, 1.0]))
        .discretization(
            DiscretizationScheme::StaggeredGrid,
            Grid::new(30, 30)
        )
        .device(Device::CPU)
        .log_output("../logs/test_divergence");


    let mut session = simulation_compiler.compile(sim_def)?;
    // session.set_vector_field_func("Velocity",
    //     |x, y| (2.0*PI*x).sin()*(2.0*PI*y).cos(), 
    //     |x, y| -(2.0*PI*x).cos()*(2.0*PI*y).sin()
    // );

    session.set_vector_field_func("Vector", 
        |x, y| x*x + x*y,
        |x, y| 3.0*x*y + y*y,
    );

    session.execute()?;

    let lap_read_back = session.read_scalar_field("Divergence");

    plotting::plot_scalar(&lap_read_back, 30, 30, "../logs/test_divergence/output.png").unwrap();
    println!("Values: {:?}", lap_read_back);

    Ok(())
}

#[rstest]
fn test_advection_with_interpolation() -> anyhow::Result<()> {
    let _stdout_subscriber = tracing_subscriber::fmt::init();
    let v = VectorField::new("Vector");

    let grad = v.grad();
    let advection = &grad * &v.as_expr();

    let sim_def = definition!(
        expressions: [advection.persist("Advection"), grad.persist("Gradient")],
        equations: []
    );

    let simulation_compiler = SimulationCompiler::new()
        .domain(Domain::new([0.0, 1.0], [0.0, 1.0]))
        .discretization(
            DiscretizationScheme::StaggeredGrid,
            Grid::new(30, 30)
        )
        .device(Device::CPU)
        .log_output("../logs/test_advection_with_interpolation");


    let mut session = simulation_compiler.compile(sim_def)?;


    session.set_vector_field_func("Vector", 
        |x, y| x*x + y,
        |x, y| y*y - x,
    );

    session.execute()?;

    let adv_read_back = session.read_vector_field("Advection");

    plotting::plot_vector(&adv_read_back, 30, 30, "../logs/test_advection_with_interpolation/output.png").unwrap();

    Ok(())
}

#[rstest]
fn test_poisson_solver() -> anyhow::Result<()> {
    let _stdout_subscriber = tracing_subscriber::fmt::init();
    let rhs = ScalarField::new("RHS");
    let p = ScalarField::new("Solution");

    let poisson = p.laplacian_op().equals(rhs.as_expr());

    let sim_def = definition!(
        expressions: [p.as_expr()],
        equations: [poisson],
        boundary_conditions: [
            p.dirichlet(Boundary::All, [0.0])
        ]
    );

    let simulation_compiler = SimulationCompiler::new()
        .domain(Domain::new([0.0, 1.0], [0.0, 1.0]))
        .discretization(
            DiscretizationScheme::StaggeredGrid,
            Grid::new(80, 80)
        )
        .device(Device::CPU)
        .log_output("../logs/test_poisson_solver");


    let mut session = simulation_compiler.compile(sim_def)?;


    session.set_scalar_field_func("RHS", 
        |x, y| -2.0*PI*PI*(PI*x).sin()*(PI*y).sin(),
    );

    session.execute()?;

    let readback = session.read_scalar_field("Solution");

    plotting::plot_scalar(&readback, 80, 80, "../logs/test_poisson_solver/output.png").unwrap();

    Ok(())
}

#[rstest]
fn test_plan_optimization() -> anyhow::Result<()> {
    let _stdout_subscriber = tracing_subscriber::fmt::init();
    let a = VectorField::new("a");
    let b = ScalarField::new("b");
    let c = ScalarField::new("c");

    let expr = -&(&c.as_expr() + &(&(2.0 * &a).div() - &(3.0 * &b)));

    let sim_def = definition!(
        expressions: [expr.persist("Output")],
        equations: [],
        boundary_conditions: []
    );

    let simulation_compiler = SimulationCompiler::new()
        .domain(Domain::new([0.0, 1.0], [0.0, 1.0]))
        .discretization(
            DiscretizationScheme::StaggeredGrid,
            Grid::new(80, 80)
        )
        .device(Device::CPU)
        .log_output("../logs/test_plan_optimization");


    let _ = simulation_compiler.compile(sim_def)?;

    Ok(())
}