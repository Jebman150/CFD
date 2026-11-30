use std::collections::HashMap;

use crate::{discretization::{discrete_plan::{BufferID, DiscreteBuffer, DiscretePlan}, storage_layout::StorageLayout}, finalization::compiled_plan::{data::{CompiledBuffer, CompiledBufferID, CompiledComponent}, execution::CompiledOperation, memory::{BufferAllocation, MemoryPlan}}, optimization::optimized_plan::{FusedNode, OptimizedPlan}};



pub struct PlanCompiler<'a> {
    optimized_plan: &'a OptimizedPlan,
    discrete_plan: &'a DiscretePlan,
    storage_layout: &'a StorageLayout,
}

impl<'a> PlanCompiler<'a> {
    pub fn new(
        optimized_plan: &'a OptimizedPlan,
        discrete_plan: &'a DiscretePlan,
        storage_layout: &'a StorageLayout,
    ) -> Self {
        Self {
            optimized_plan,
            discrete_plan,
            storage_layout
        }
    }

    pub fn compile(&self) -> anyhow::Result<super::CompiledPlan> {
        // 1. Resolve logical buffer IDs.

        let (buffer_id_to_logical_id, buffers) = self.resolve_ids_to_logical_ids();

        // 4. Resolve operation parameters.

        // 5. Validate input/output compatibility.

        // 6. Resolve boundary conditions.

        // 7. Calculate buffer lifetimes.

        let buffer_allocation = self.calculate_buffer_lifetimes(&buffer_id_to_logical_id);

        // 8. Perform memory-slot allocation.

        let memory_plan = self.create_memory_plan(&buffer_id_to_logical_id, &buffer_allocation, &buffers);
        let operands = memory_plan.extract_operands();

        // 9. Build the final execution schedule.

        // 10. Resolve external inputs and outputs.


        Ok(super::CompiledPlan {
            operands,
            buffers,
            memory: memory_plan,
        })
    }

    fn resolve_ids_to_logical_ids(&self) -> (HashMap<BufferID, CompiledBufferID>, Vec<CompiledBuffer>) {
        let mut buffer_id_to_logical_id: HashMap<BufferID, CompiledBufferID> = HashMap::new();
        let buffers = self.optimized_plan.active_buffers.iter()
            .map(|buffer_id| {
                let buffer = self.discrete_plan.buffers.get(buffer_id).unwrap();
                self.compile_buffer(buffer).map(|b| {
                    buffer_id_to_logical_id.insert(buffer.id, b.id);
                    b
                })
            })
            .flatten()
            .collect::<Vec<CompiledBuffer>>();

        (buffer_id_to_logical_id, buffers)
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

    fn calculate_buffer_lifetimes(&self, buffer_id_to_logical_id: &HashMap<BufferID, CompiledBufferID>) -> HashMap<&BufferID, BufferAllocation> {
        let mut buffer_allocation = HashMap::new();
        for (index, op) in self.optimized_plan.nodes.iter().enumerate() {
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

        for (id, buffer) in self.discrete_plan.buffers.iter() {
            if !buffer.is_persistent { continue; }
            buffer_allocation.get_mut(id).unwrap().start = 0;
            buffer_allocation.get_mut(id).unwrap().end = self.optimized_plan.nodes.len();
        }

        for (buf_id, allocation) in buffer_allocation.iter() {
            if allocation.end == allocation.start {
                tracing::warn!("({}) has zero lifetime ({} - {})", buf_id.0, allocation.start, allocation.end);
            }
        }

        buffer_allocation
    }

    fn create_memory_plan(
        &self,
        buffer_id_to_logical_id: &HashMap<BufferID, CompiledBufferID>,
        buffer_allocation: &HashMap<&BufferID, BufferAllocation>,
        buffers: &[CompiledBuffer]
    ) -> MemoryPlan {
        let mut memory_plan = MemoryPlan::new();
        for (id, buffer_allocation) in buffer_allocation.iter() {
            let compiled_id = *buffer_id_to_logical_id.get(id).unwrap();
            memory_plan.request_slot(
                compiled_id,
                buffers.iter().find(|b| b.id == compiled_id).unwrap().full_element_count,
                buffer_allocation.start as u32,
                buffer_allocation.end as u32,
            );
        }
        memory_plan
    }
}