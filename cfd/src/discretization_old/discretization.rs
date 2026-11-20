use crate::{SimulationSettings, discretization::buffer_storage_layout::{Axis, BufferLayout, BufferMetadata, BufferStorageLayout, FieldLocation}, execution_planner::execution_plan::PlannedNode, maths::datatypes::ValueType, simulation_program::cpu::cpu_program::CPUKernel};

pub mod general_kernels;
pub mod staggered_grid;

pub trait Discretization {
    fn create_buffer_layout(
        &self,
        value_type: ValueType,
    ) -> BufferLayout;
}

pub trait CPUDiscretization {
    fn compile_kernel(
        &self,
        node: &PlannedNode,
        settings: &SimulationSettings,
    ) -> anyhow::Result<Option<Box<dyn CPUKernel>>>;
}

fn create_cell_located_metadata(nx: usize, ny: usize) -> BufferMetadata {
    BufferMetadata {
        location: FieldLocation::Cell,
        shape: [nx, ny],
        strides: [1, nx]
    }
}

fn create_face_located_metadata(nx: usize, ny: usize, axis: Axis) -> BufferMetadata {
    let nx = nx + 1 * (axis == Axis::X) as usize;
    let ny = ny + 1 * (axis == Axis::Y) as usize;
    
    BufferMetadata {
        location: FieldLocation::Face(axis),
        shape: [nx, ny],
        strides: [1, nx],
    }
}

