
use egui::Key::X;

use crate::{SimulationSettings, discretization::buffer_storage_layout::{Axis, BufferStorageLayout}, execution_planner::execution_plan::ExecutionPlan, simulation_program::cpu::{cpu_execution_context::{CPUExecutionContext, FieldData}, cpu_program::CPUProgram}};

pub mod cpu_program;
pub mod cpu_execution_context;

pub struct CPUSession {
    program: CPUProgram,
    context: CPUExecutionContext,

    settings: SimulationSettings,
}

impl CPUSession {
    pub fn new(storage_layout: BufferStorageLayout, plan: ExecutionPlan, settings: &SimulationSettings) -> Self {
        let program = CPUProgram::compile(&plan, &settings);
        let context = CPUExecutionContext::compile(storage_layout, plan);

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

        match buffer {
            FieldData::Scalar(data) => data.fill(value),
            FieldData::Vector([x_comp, y_comp]) => {
                x_comp.fill(value);
                y_comp.fill(value);
            }
        }
    }

    fn set_scalar_field_func(&mut self, label: &str, initializer: fn(f32, f32) -> f32) {
        let buffer_id = self.context.get_buffer_id(label.to_string());
        let buffer = self.context.get_buffer_mut(&buffer_id);

        let domain = &self.settings.domain;
        let grid = &self.settings.grid;
        let d_scheme = &self.settings.discretization_scheme;

        match buffer {
            FieldData::Scalar(data) => {
                for i in 0..data.len() {
                    let (x, y) = d_scheme.scalar_idx_to_domain_pos(i, grid, domain);

                    data[i] = initializer(x, y);
                }
            },
            FieldData::Vector(..) => panic!("Cannot set vector field with scalar initializer!"),
        }
    }

    fn set_vector_field_func(&mut self, label: &str, x_init: fn(f32, f32) -> f32, y_init: fn(f32, f32) -> f32) {
        let buffer_id = self.context.get_buffer_id(label.to_string());
        let buffer = self.context.get_buffer_mut(&buffer_id);

        let domain = &self.settings.domain;
        let grid = &self.settings.grid;
        let d_scheme = &self.settings.discretization_scheme;

        match buffer {
            FieldData::Scalar(..) => panic!("Cannot set scalar field with vector initializer!"),
            FieldData::Vector([x_comp, y_comp]) => {
                for i in 0..x_comp.len() {
                    let (x, y) = d_scheme.vector_idx_to_domain_pos(i, grid, domain, Axis::X);

                    x_comp[i] = x_init(x, y);
                }
                for i in 0..y_comp.len() {
                    let (x, y) = d_scheme.vector_idx_to_domain_pos(i, grid, domain, Axis::Y);

                    y_comp[i] = y_init(x, y);
                }
            },
        }
        
    }

    fn read_scalar_field(&self, label: &str) -> Vec<f32> {
        let buffer_id = self.context.get_buffer_id(label.to_string());
        let buffer = self.context.get_buffer_ref(&buffer_id);

        match buffer {
            FieldData::Scalar(data) => data.clone(),
            FieldData::Vector(..) => panic!("Expected scalar field for read out!"),
        }
    }

    fn read_vector_field(&self, label: &str) -> [Vec<f32>; 2] {
        let buffer_id = self.context.get_buffer_id(label.to_string());
        let buffer = self.context.get_buffer_ref(&buffer_id);

        match buffer {
            FieldData::Scalar(..) => panic!("Expected scalar field for read out!"),
            FieldData::Vector([x, y]) => [x.clone(), y.clone()],
        }
    }
}