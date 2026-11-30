use std::collections::HashMap;

use crate::{discretization::{discrete_plan::{BufferID, DiscreteBuffer, DiscretePlan}, storage_layout::StorageLayout}, math_planner::execution_plan::ExecutionPlan, maths::{boundary_conditions::BoundaryConditionDef, expressions::StorageType}};



#[derive(Debug, Clone)]
pub struct FieldData {
    pub dimensions: Vec<[usize; 2]>,
    pub components: Vec<Vec<f32>>,
}


pub struct CPUExecutionContext {
    buffers: HashMap<BufferID, FieldData>,
    boundary_conditions: HashMap<BufferID, Box<dyn BoundaryConditionDef>>,

    label_bindings: HashMap<String, BufferID>,
}

impl CPUExecutionContext {
    pub fn compile(layout: &StorageLayout, plan: &DiscretePlan, execution_plan: &ExecutionPlan) -> Self {
        tracing::info!("Instantiating buffers");
        todo!()
        /*let buffers = plan.buffers.values().map(|b| (b.id, Self::create_buffer(layout, &b))).collect();

        let mut label_bindings = HashMap::new();
        for b in execution_plan.buffers.values() {
            let StorageType::Persistent { label } = &b.storage_type else {
                continue;
            };

            label_bindings.insert(label.clone(), b.buffer_id);
        }

        tracing::info!("Context successfully created");

        Self {
            buffers,
            label_bindings,
            boundary_conditions: execution_plan.boundary_conditions.clone()
        }*/
    }

    fn create_buffer(layout: &StorageLayout, buffer: &DiscreteBuffer) -> FieldData {
        FieldData {
            dimensions: buffer.representation.components.iter()
                .map(|comp| {
                    let layout = layout.dof_space_layouts.get(comp).expect("No space layout found");
                    layout.dimensions
                })
                .collect(),
            components: buffer.representation.components.iter()
                .map(|comp| {
                    let layout = layout.dof_space_layouts.get(comp).expect("No space layout found");
                    vec![0.0; layout.element_count]
                })
                .collect()
        }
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

    pub fn get_boundary_conditions(&self, buffer_id: &BufferID) -> Option<&Box<dyn BoundaryConditionDef>> {
        self.boundary_conditions.get(buffer_id) /*{
            Some(bc) => bc,
            None => {
                tracing::error!("Could not find boundary condition for buffer ({})", buffer_id.0);
                tracing::info!("Available boundary conditions in the context: {:?}", self.boundary_conditions.keys().map(|k| k.0).collect::<Vec<usize>>());
                panic!("Invalid boundary conditions!");
            }
        }*/
    }
}