use std::collections::HashMap;

use crate::{SimulationSettings, discretization::{discrete_plan::{DiscreteBuffer, DiscretePlan}, storage_layout::StorageLayout}, execution_planner::execution_plan::{BufferID, ExecutionPlan}, finalization::compiled_plan::{data::{CompiledBuffer, CompiledBufferID, CompiledComponent}, memory::{BufferAllocation, MemoryPlan}}, maths::expressions::StorageType};



pub struct PlanCompiler<'a> {
    execution_plan: &'a ExecutionPlan,
    discrete_plan: &'a DiscretePlan,
    storage_layout: &'a StorageLayout,
    settings: &'a SimulationSettings,
}

impl<'a> PlanCompiler<'a> {
    pub fn new(
        execution_plan: &'a ExecutionPlan,
        discrete_plan: &'a DiscretePlan,
        storage_layout: &'a StorageLayout,
        settings: &'a SimulationSettings,
    ) -> Self {
        Self {
            execution_plan,
            discrete_plan,
            storage_layout,
            settings
        }
    }

    pub fn compile(&self) -> anyhow::Result<super::CompiledPlan> {
        // 1. Resolve logical buffer IDs.
        let mut buffer_id_to_logical_id: HashMap<BufferID, usize> = HashMap::new();
        let buffers = self.discrete_plan.buffers.values()
            .enumerate()
            .map(|(index, buffer)| {
                buffer_id_to_logical_id.insert(buffer.id, index);
                self.compile_buffer(buffer)
            })
            .flatten()
            .collect::<Vec<CompiledBuffer>>();

        // 2. Resolve all discrete buffer layouts.

        // 3. Resolve component offsets and strides.

        // 4. Resolve operation parameters.

        // 5. Validate input/output compatibility.

        // 6. Resolve boundary conditions.

        // 7. Calculate buffer lifetimes.

        let mut buffer_allocation = HashMap::new();
        for (index, op) in self.discrete_plan.nodes.iter().enumerate() {
            for input in op.input_buffers.iter() {
                let entry = buffer_allocation.entry(input).or_insert(BufferAllocation {
                    buffer_id: *buffer_id_to_logical_id.get(&input).unwrap(),
                    start: index,
                    end: index,
                });

                entry.end = index;
            }

            buffer_allocation.insert(&op.output_buffer, BufferAllocation {
                buffer_id: *buffer_id_to_logical_id.get(&op.output_buffer).unwrap(),
                start: index,
                end: index
            });
        }

        for (id, _) in self.execution_plan.buffers.iter().filter(|(_, b)| b.storage_type != StorageType::Temporary) {
            buffer_allocation.get_mut(id).unwrap().start = 0;
            buffer_allocation.get_mut(id).unwrap().end = self.discrete_plan.nodes.len();
        }

        for (buf_id, allocation) in buffer_allocation.iter() {
            if allocation.end == allocation.start {
                tracing::warn!("({}) has zero lifetime ({} - {})", buf_id.0, allocation.start, allocation.end);
            }
        }

        // 8. Perform memory-slot allocation.

        let mut memory_plan = MemoryPlan::new();
        for (id, buffer_allocation) in buffer_allocation.iter() {
            let logical_index = *buffer_id_to_logical_id.get(id).unwrap();
            memory_plan.request_slot(
                logical_index,
                buffers[logical_index].full_element_count,
                buffer_allocation.start as u32,
                buffer_allocation.end as u32,
            );
        }

        // 9. Build the final execution schedule.

        // 10. Resolve external inputs and outputs.


        Ok(super::CompiledPlan {
            buffers,
            memory: memory_plan,
        })
    }

    fn compile_buffer(&self, buffer: &DiscreteBuffer) -> anyhow::Result<CompiledBuffer> {
        let components = buffer.representation.components.iter()
            .map(|space_id| {
                let Some(space) = self.storage_layout.dof_space_layouts.get(space_id) else {
                    anyhow::bail!("No space layout found for buffer with id ({}). Requested ({}) but only ({:?}) were found.",
                        buffer.id.0,
                        space_id.0,
                        self.storage_layout.dof_space_layouts
                            .keys()
                            .map(|k| k.0)
                            .collect::<Vec<usize>>()
                    )
                };
                Ok(space.dimensions)
            })
            .flatten()
            .map(|shape| CompiledComponent { shape })
            .collect::<Vec<CompiledComponent>>();

        let full_element_count = components.iter()
            .map(|c| c.shape[0] * c.shape[1])
            .sum::<usize>();

        tracing::info!("Compiled buffer {}", buffer.id.0);
        Ok(CompiledBuffer {
            id: CompiledBufferID::new(),
            components,
            full_element_count
        })
    }
}