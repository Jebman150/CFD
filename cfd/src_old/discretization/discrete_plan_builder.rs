use std::collections::HashMap;

use gpu::ExecutionPlan;

use crate::{discretization::discrete_plan::{BufferID, DiscreteBuffer, DiscreteNode, DiscreteOp, DiscreteOperation, DiscretePlan, DiscreteTy, DiscreteValue}, execution_plan::PlanBuilder, math_planner::execution_plan::NodeID};


pub struct DiscretePlanBuilder {
    pub builder: PlanBuilder<DiscreteOp, DiscreteTy>,
    pub nodes: Vec<DiscreteNode>,
    pub buffers: HashMap<BufferID, DiscreteBuffer>,
    pub persistent_buffers: Vec<BufferID>,
    pub node_outputs: HashMap<NodeID, BufferID>,
}

impl DiscretePlanBuilder {
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            buffers: HashMap::new(),
            persistent_buffers: Vec::new(),
            node_outputs: HashMap::new(),
        }
    }

    pub fn insert_node(&mut self, input_buffer: BufferID, node: NodeID, operation: DiscreteOperation, representation: DiscreteValue) -> BufferID {
        let id = NodeID::new();

        let inserted_buffer = self.create_buffer(id, representation);

        let insert_position = self.nodes.iter().position(|n| n.id == node).unwrap();

        self.nodes.insert(
            insert_position,
            DiscreteNode {
                id,
                operation,
                input_buffers: vec![input_buffer],
                output_buffer: inserted_buffer,
            }
        );

        *self.nodes
            .iter_mut()
            .find(|n| n.id == node)
            .unwrap()
            .input_buffers
                .iter_mut()
                .find(|id| **id == input_buffer)
                .unwrap() = inserted_buffer;

        inserted_buffer
    }

    pub fn create_buffer(&mut self, producer: NodeID, representation: DiscreteValue) -> BufferID {
        let buffer_id = BufferID::new();

        self.buffers.insert(
            buffer_id,
            DiscreteBuffer {
                id: buffer_id,
                producer,
                is_persistent: false,
                representation,
            }
        );
        buffer_id
    }

    pub fn ensure_representation(
        &mut self,
        node: NodeID,
        input: NodeID,
        source: &DiscreteValue,
        target: &DiscreteValue,
    ) -> anyhow::Result<BufferID> {
        anyhow::ensure!(source.components.len() == target.components.len(), "Dimension mismatch!");
        let input_buffer_id = *self.node_outputs.get(&input).unwrap();
        let mut required_interpolations = Vec::new();
        for (comp, (s, t)) in source.components.iter().zip(target.components.iter()).enumerate() {
            if s.0 != t.0 {
                required_interpolations.push((comp, *t));
            }
        }
        if required_interpolations.len() == 0 {
            return Ok(input_buffer_id);
        }
        let interpolated_buffer = self.insert_node(
            input_buffer_id,
            node,
            DiscreteOperation::Interpolate { comp_to_space: required_interpolations },
            target.clone()
        );
        Ok(interpolated_buffer)
    }

    pub fn finish(self) -> DiscretePlan {
        DiscretePlan {
            nodes: self.nodes,
            buffers: self.buffers,
        }
    }
}