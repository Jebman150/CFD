
use crate::{DiscretizationScheme, Grid, discretization::buffer_storage_layout::{BufferLayout, BufferStorageLayout, DiscretizedBuffer}, execution_planner::execution_plan::ExecutionPlan};

pub mod buffer_storage_layout;

pub fn discretize_buffers(execution_plan: &ExecutionPlan, scheme: &DiscretizationScheme, grid: &Grid) -> BufferStorageLayout {
    let mut buffers = Vec::new();
    for b in execution_plan.buffers.iter() {
        let layout = BufferLayout::from_type(b.value_type, scheme, grid);
        buffers.push(DiscretizedBuffer {
            buffer_id: b.buffer_id,
            layout,
        });
    }

    BufferStorageLayout {
        buffers
    }
}