
use std::path::PathBuf;

use crate::{Grid, discretization::{buffer_storage_layout::BufferStorageLayout, discretize_buffers}, execution_planner::{builder::GraphBuilder, execution_plan::ExecutionPlan}, simulation_definition::SimulationDefinition, simulation_program::{Session, cpu::CPUSession}, simulation_settings::{Device, DiscretizationScheme, Domain, SimulationSettings, TimeIntegrator}};


pub struct SimulationCompiler {
    settings: SimulationSettings,
    log_output: PathBuf,
}

impl SimulationCompiler {
    pub fn new() -> Self {
        Self {
            settings: Default::default(),
            log_output: PathBuf::from("./")
        }
    }

    pub fn domain(mut self, domain: Domain) -> Self {
        self.settings.domain = domain;
        self
    }

    pub fn discretization(mut self, discretization_scheme: DiscretizationScheme, grid: Grid) -> Self {
        self.settings.discretization_scheme = discretization_scheme;
        self.settings.grid = grid;
        self
    }

    pub fn time_integrator(mut self, time_integrator: TimeIntegrator) -> Self {
        self.settings.time_integrator = time_integrator;
        self
    }

    pub fn device(mut self, device: Device) -> Self {
        self.settings.device = device;
        self
    }

    pub fn log_output(mut self, path: &'static str) -> Self {
        self.log_output = PathBuf::from(path);
        self
    }

    pub fn compile(&self, top_level_definition: SimulationDefinition) -> anyhow::Result<Box<dyn Session>> {
        let execution_plan = self.create_execution_plan(top_level_definition)?;

        // TODO: Implement temporary buffer reuse

        let storage_layout = self.create_buffer_discretization(&execution_plan)?;
        

        match self.settings.device {
            Device::CPU => {
                Ok(Box::new(CPUSession::new(storage_layout, execution_plan, &self.settings)))
            },
            Device::GPU => todo!()
        }
    }

    fn create_execution_plan(&self, top_level_definition: SimulationDefinition) -> anyhow::Result<ExecutionPlan> {
        let mut graph_builder = GraphBuilder::new();
        let execution_plan = graph_builder.compile(
            &top_level_definition.get_expressions(),
            &top_level_definition.get_equations()
        );

        let mut dot_path = self.log_output.clone();
        dot_path.push("execution_plan.dot");
        let Some(dot_path_str) = dot_path.to_str() else {
            tracing::warn!("Could not write execution plan to dot file {:?}", dot_path);
            return Ok(execution_plan);
        };

        let mut svg_path = dot_path.clone();
        svg_path.set_file_name("execution_plan.svg");
        let Some(svg_path_str) = svg_path.to_str() else {
            tracing::warn!("Could not draw execution plan to svg file {:?}", svg_path);
            return Ok(execution_plan);
        };

        execution_plan.to_dot(dot_path_str);
        std::process::Command::new("dot")
            .args([
                "-Tsvg",
                dot_path_str,
                "-o",
                svg_path_str,
            ])
            .status()
            .expect("Failed to execute Graphviz");

        Ok(execution_plan)
    }

    fn create_buffer_discretization(&self, execution_plan: &ExecutionPlan) -> anyhow::Result<BufferStorageLayout> {
        Ok(discretize_buffers(execution_plan, &self.settings.discretization_scheme, &self.settings.grid))
    }
}