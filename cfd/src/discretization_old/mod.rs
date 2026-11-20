use crate::{discretization::{buffer_storage_layout::{BufferStorageLayout, DiscretizedBuffer}, discretization::Discretization}, execution_planner::execution_plan::ExecutionPlan};

pub mod discretization;
pub mod buffer_storage_layout;

pub fn discretize_buffers(execution_plan: &ExecutionPlan, discretization: &dyn Discretization) -> BufferStorageLayout {
    let buffers = execution_plan.buffers.iter()
        .map(|(buffer_id, b)| {
            let layout = discretization.create_buffer_layout(b.value_type);
            DiscretizedBuffer {
                buffer_id: *buffer_id,
                layout
            }
        })
        .collect();

    BufferStorageLayout {
        buffers
    }
}