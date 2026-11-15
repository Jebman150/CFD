use std::collections::HashMap;

use crate::{Domain, discretization::buffer_storage_layout::{BufferLayout, BufferStorageLayout, DiscretizedBuffer}, execution_planner::execution_plan::{BufferID, ExecutionPlan}, maths::{datatypes::FieldID, expressions::StorageType}};



#[derive(Debug, Clone)]
pub enum FieldData {
    Scalar(Vec<f32>),
    Vector([Vec<f32>; 2]),
}


pub struct CPUExecutionContext {
    buffers: HashMap<BufferID, FieldData>,

    label_bindings: HashMap<String, BufferID>,
}

impl CPUExecutionContext {
    pub fn compile(layout: BufferStorageLayout, plan: ExecutionPlan) -> Self {
        let buffers = layout.buffers.iter().map(|b| (b.buffer_id, Self::create_buffer(&b))).collect();

        let mut label_bindings = HashMap::new();
        for b in plan.buffers.iter() {
            let StorageType::Persistent { label } = &b.storage_type else {
                continue;
            };

            label_bindings.insert(label.clone(), b.buffer_id);
        }

        Self {
            buffers,
            label_bindings
        }
    }

    fn create_buffer(buffer: &DiscretizedBuffer) -> FieldData {
        match &buffer.layout {
            BufferLayout::Scalar { meta } => FieldData::Scalar(Self::init_field(&meta.shape)),
            BufferLayout::Vector { components } => {
                let comp_0 = Self::init_field(&components[0].shape);
                let comp_1 = Self::init_field(&components[1].shape);
                FieldData::Vector([
                    comp_0,
                    comp_1
                ])
            },
        }
    }

    fn init_field(shape: &[usize; 2]) -> Vec<f32> {
        let total = shape[0] * shape[1];
        vec![0.0; total]
    }

    pub fn get_buffer_id(&self, label: String) -> BufferID {
        let Some(buffer_id) = self.label_bindings.get(&label) else {
            panic!("Could not find buffer id for label {}", label);
        };
        buffer_id.clone()
    }

    pub fn get_buffer_ref(&self, buffer_id: &BufferID) -> &FieldData {
        let Some(buffer) = self.buffers.get(buffer_id) else {
            panic!("Could not find buffer for id {}", buffer_id.0);
        };
        buffer
    }

    pub fn get_buffer_mut(&mut self, buffer_id: &BufferID) -> &mut FieldData {
        let Some(buffer) = self.buffers.get_mut(buffer_id) else {
            panic!("Could not find buffer for id {}", buffer_id.0);
        };
        buffer
    }
}