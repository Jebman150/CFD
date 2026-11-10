use crate::{simulation_compilation::SimulationCompiler, simulation_description::SimulationDescription};

mod simulation_description;
mod simulation_compilation;

fn main() {
    let _stdout_subscriber = tracing_subscriber::fmt::init();
    let simulation_description = SimulationDescription::new();

    let compiler = SimulationCompiler::new();
    compiler.compile_simulation(simulation_description);


}