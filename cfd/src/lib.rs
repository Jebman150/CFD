

mod maths;
mod execution_planner;
mod discretization;

mod simulation_settings;
mod simulation_definition;
mod simulation_compiler;
mod simulation_program;


pub use simulation_compiler::SimulationCompiler;

pub use simulation_definition::SimulationDefinition;
pub use simulation_settings::*;

pub use maths::datatypes::scalar_field::ScalarField;
pub use maths::datatypes::vector_field::VectorField;



fn main() {
    let _stdout_subscriber = tracing_subscriber::fmt::init();

    /*
    let mut session = CPUSession::new(&discrete_plan, grid.clone());
    session.set_scalar_field_func(&v.field_id, |(x, y)| x*x + y*y);

    session.execute_program();
    
    let divergence = session.read_scalar_data("Divergence");
    plot_scalar_field(&divergence, &grid, "logs/divergence.svg").unwrap();
    println!("Divergence readout: {:?}", divergence);
    */
}

/*

fn plot_scalar_field(data: &[f32], grid: &Grid, out: &str) -> anyhow::Result<()> {
    let area = plotters::backend::SVGBackend::new(out, (1024, 760)).into_drawing_area();

    area.fill(&WHITE)?;

    let x_axis = (0.0..1.0).step(grid.dx as f64);
    let z_axis = (0.0..1.0).step(grid.dy as f64);

    let mut chart = ChartBuilder::on(&area)
        .caption("3D Plot Test", ("sans", 20))
        .build_cartesian_3d(x_axis.clone(), 0.0..5.0, z_axis.clone())?;

    chart.with_projection(|mut pb| {
        pb.yaw = 0.5;
        pb.scale = 0.9;
        pb.into_matrix()
    });

    chart
        .configure_axes()
        .light_grid_style(BLACK.mix(0.15))
        .max_light_lines(3)
        .draw()?;

    chart
        .draw_series(
            SurfaceSeries::xoz(
                (0..grid.nx).map(|x| x as f64 / grid.nx as f64),
                (0..grid.ny).map(|y| y as f64 / grid.ny as f64),
                |x, y| {
                    let x = x / grid.dx as f64;
                    let y = y / grid.dy as f64;
                    let i = (y * grid.nx as f64 + x) as usize;
                    data[i] as f64
                },
            )
            .style(BLUE.mix(0.2).filled()),
        )?
        .label("Surface")
        .legend(|(x, y)| Rectangle::new([(x + 5, y - 5), (x + 15, y + 5)], BLUE.mix(0.5).filled()));

    chart.configure_series_labels().border_style(BLACK).draw()?;

    area.present().expect("Unable to write result to file, please make sure 'plotters-doc-data' dir exists under current dir");
    println!("Result has been saved to {}", out);
    Ok(())
}
    */