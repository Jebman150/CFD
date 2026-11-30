
use std::path::PathBuf;

use crate::{Grid, discretization::{Discretization, StorageLayoutGeneration, discrete_plan::DiscretePlan, staggered_grid::StaggeredGrid, storage_layout::StorageLayout}, math_planner::{builder::GraphBuilder, execution_plan::{self, ExecutionPlan}}, finalization::compiled_plan::{CompiledPlan, compiler::PlanCompiler}, logging::Dottable, optimization::{optimized_plan::{self, OptimizedPlan}, optimizer::Optimizer}, simulation_definition::SimulationDefinition, simulation_program::{Session, cpu::CPUSession}, simulation_settings::{Device, DiscretizationScheme, Domain, SimulationSettings, TimeIntegrator}};


pub struct SimulationCompiler {
    settings: SimulationSettings,
    log_output: PathBuf,
}

impl SimulationCompiler {
    pub fn new() -> Self {
        let settings: SimulationSettings = Default::default();

        Self {
            settings,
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

        let discretization = Box::new(match self.settings.discretization_scheme {
            DiscretizationScheme::StaggeredGrid => StaggeredGrid::new(self.settings.grid.nx, self.settings.grid.ny),
        });

        let discrete_plan = discretization.discretize(&execution_plan)?;

        if let Err(msg) = self.render_plan(&discrete_plan, "discrete_plan") {
            tracing::warn!("{:?}", msg);
        }

        let optimized_plan = self.optimize_plan(&discrete_plan)?;

        self.render_plan(&optimized_plan, "optimized_plan")?;

        let storage_layout = discretization.generate_storage_layout(&discrete_plan);

        let compiled_plan = self.finalize(&optimized_plan, &discrete_plan, &storage_layout)?;
        
        compiled_plan.memory.print();
        let mut svg_path = self.log_output.clone();
        svg_path.push("memory.svg");
        let Some(svg_path_str) = svg_path.to_str() else {
            anyhow::bail!("Could not draw memory plan to svg file {:?}", svg_path)
        };
        std::fs::write(
            svg_path_str,
            compiled_plan.memory.to_svg()
        ).unwrap();

        todo!();
        
        // TODO: Implement kernel fusion for GPU device

        tracing::info!("Compilation process completed. Creating session.");

        match self.settings.device {
            Device::CPU => Ok(Box::new(CPUSession::new(
                &storage_layout,
                &discrete_plan,
                &execution_plan,
                &self.settings
            ))),
            Device::GPU => todo!()
        }
    }

    fn create_execution_plan(&self, top_level_definition: SimulationDefinition) -> anyhow::Result<ExecutionPlan> {
        let mut graph_builder = GraphBuilder::new();
        let execution_plan = graph_builder.compile(
            &top_level_definition.get_expressions(),
            &top_level_definition.get_equations(),
            &top_level_definition.get_boundary_conditions()
        );

        if let Err(msg) = self.render_plan(&execution_plan, "execution_plan") {
            tracing::warn!("{:?}", msg);
        }

        Ok(execution_plan)
    }

    fn render_plan(&self, plan: &dyn Dottable, name: &str) -> anyhow::Result<()> {
        let mut dot_path = self.log_output.clone();
        dot_path.push(&format!("{}.dot", name));
        let Some(dot_path_str) = dot_path.to_str() else {
            anyhow::bail!("Could not write execution plan to dot file {:?}", dot_path)
        };

        let mut svg_path = dot_path.clone();
        svg_path.set_file_name(&format!("{}.svg", name));
        let Some(svg_path_str) = svg_path.to_str() else {
            anyhow::bail!("Could not draw execution plan to svg file {:?}", svg_path)
        };

        plan.to_dot(dot_path_str);
        std::process::Command::new("dot")
            .args([
                "-Tsvg",
                dot_path_str,
                "-o",
                svg_path_str,
            ])
            .status()
            .expect("Failed to execute Graphviz");

        Ok(())
    }

    fn optimize_plan(&self, discrete_plan: &DiscretePlan) -> anyhow::Result<OptimizedPlan> {
        let mut compiler = Optimizer::new(discrete_plan);
        compiler.optimize()
    }

    fn finalize(&self, optimized_plan: &OptimizedPlan, discrete_plan: &DiscretePlan, storage_layout: &StorageLayout) -> anyhow::Result<CompiledPlan> {
        let compiler = PlanCompiler::new(optimized_plan, discrete_plan, storage_layout);
        compiler.compile()
    }
}