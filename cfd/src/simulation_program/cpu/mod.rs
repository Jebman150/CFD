use crate::{SimulationSettings, discretization::{discrete_plan::{Axis, DiscretePlan}, storage_layout::StorageLayout}, execution_planner::execution_plan::ExecutionPlan, simulation_program::cpu::{cpu_execution_context::CPUExecutionContext, cpu_program::CPUProgram}};

pub mod cpu_program;
pub mod cpu_execution_context;

pub struct CPUSession {
    program: CPUProgram,
    context: CPUExecutionContext,

    settings: SimulationSettings,
}

impl CPUSession {
    pub fn new(storage_layout: &StorageLayout, discrete_plan: &DiscretePlan, execution_plan: &ExecutionPlan, settings: &SimulationSettings) -> Self {
        tracing::info!("Compiling program");
        let program = CPUProgram::compile(storage_layout, discrete_plan, execution_plan, settings);
        tracing::info!("Creating execution context");
        let context = CPUExecutionContext::compile(storage_layout, discrete_plan, execution_plan);

        tracing::info!("Session fully created and ready for execution");
        Self {
            program,
            context,
            settings: settings.clone()
        }
    }
}

impl super::Session for CPUSession {
    fn execute(&mut self) -> anyhow::Result<()> {
        for op in self.program.operations.iter() {
            op.execute(&mut self.context)?;
        }
        Ok(())
    }

    fn set_scalar_field(&mut self, label: &str, value: f32) {
        let buffer_id = self.context.get_buffer_id(label.to_string());
        let buffer = self.context.get_buffer_mut(&buffer_id);

        for comp in buffer.components.iter_mut() {
            comp.fill(value);
        }
    }

    fn set_scalar_field_func(&mut self, label: &str, initializer: fn(f32, f32) -> f32) {
        let buffer_id = self.context.get_buffer_id(label.to_string());
        let buffer = self.context.get_buffer_mut(&buffer_id);

        let domain = &self.settings.domain;
        let grid = &self.settings.grid;
        let d_scheme = &self.settings.discretization_scheme;

        if buffer.components.len() > 1 {
            tracing::warn!("Called set_scalar_field_func for field with more than one component. The operation will be skipped!");
            return;
        }

        for (i, val) in buffer.components[0].iter_mut().enumerate() {
            let (x, y) = d_scheme.scalar_idx_to_domain_pos(i, grid, domain);

            *val = initializer(x, y);
        }
    }

    fn set_vector_field_func(&mut self, label: &str, x_init: fn(f32, f32) -> f32, y_init: fn(f32, f32) -> f32) {
        let buffer_id = self.context.get_buffer_id(label.to_string());
        let buffer = self.context.get_buffer_mut(&buffer_id);

        let domain = &self.settings.domain;
        let grid = &self.settings.grid;
        let d_scheme = &self.settings.discretization_scheme;

        if buffer.components.len() != 2 {
            tracing::warn!("Called set_vector_field_func for field with more or less than two components. The operation will be skipped!");
            return;
        }

        for (i, val) in buffer.components[0].iter_mut().enumerate() {
            let (x, y) = d_scheme.vector_idx_to_domain_pos(i, grid, domain, Axis::X);

            *val = x_init(x, y);
        }
        for (i, val) in buffer.components[1].iter_mut().enumerate() {
            let (x, y) = d_scheme.vector_idx_to_domain_pos(i, grid, domain, Axis::Y);

            *val = y_init(x, y);
        }
    }

    fn read_scalar_field(&self, label: &str) -> Vec<f32> {
        let buffer_id = self.context.get_buffer_id(label.to_string());
        let buffer = self.context.get_buffer_ref(&buffer_id);

        if buffer.components.len() > 1 {
            tracing::warn!("Called read_scalar_field for field with more than one component. This will only return the first component!");
        }
        buffer.components[0].clone()
    }

    fn read_vector_field(&self, label: &str) -> [Vec<f32>; 2] {
        let buffer_id = self.context.get_buffer_id(label.to_string());
        let buffer = self.context.get_buffer_ref(&buffer_id);

        if buffer.components.len() != 2 {
            tracing::warn!("Called read_vector_field for field with more or less than two components. This operation may fail or return just the first two components!");
        }
        [buffer.components[0].clone(), buffer.components[1].clone()]
    }
}