use std::collections::HashMap;

use crate::{discretization::discrete_plan::{DiscreteBuffer, DiscreteNode, DiscreteOperation, DiscretePlan, DiscreteValue}, execution_planner::execution_plan::{BufferID, ExecutionPlan, NodeID}};


pub struct DiscretePlanBuilder {
    pub nodes: Vec<DiscreteNode>,
    pub buffers: HashMap<BufferID, DiscreteBuffer>,
}

impl DiscretePlanBuilder {
    pub fn from_copy(execution_plan: &ExecutionPlan) -> anyhow::Result<Self> {
        Ok(Self {
            nodes: execution_plan.nodes.iter().map(|n| 
                DiscreteOperation::transform(n.operation.clone())
                .map(|op| op.map(|op| DiscreteNode {
                    id: n.id,
                    operation: op,
                    input_buffers: n.input_buffers.clone(),
                    output_buffer: n.output_buffer,
                }))
            )
            .flatten()
            .flatten()
            .collect(),
            buffers: HashMap::new(),
        })
    }

    pub fn insert_node(&mut self, input_buffer: BufferID, node: NodeID, operation: DiscreteOperation, representation: DiscreteValue) -> BufferID {
        let inserted_buffer = self.create_buffer(representation);

        let id = NodeID::new();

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

    pub fn create_buffer(&mut self, representation: DiscreteValue) -> BufferID {
        let buffer_id = BufferID::new();

        self.buffers.insert(
            buffer_id,
            DiscreteBuffer {
                id: buffer_id,
                representation,
            }
        );
        buffer_id
    }

    pub fn ensure_representation(
        &mut self,
        node: NodeID,
        buffer: BufferID,
        source: &DiscreteValue,
        target: &DiscreteValue,
    ) -> anyhow::Result<BufferID> {
        anyhow::ensure!(source.components.len() == target.components.len(), "Dimension mismatch!");
        let mut required_interpolations = Vec::new();
        for (comp, (s, t)) in source.components.iter().zip(target.components.iter()).enumerate() {
            if s.0 != t.0 {
                required_interpolations.push((comp, *t));
            }
        }
        if required_interpolations.len() == 0 {
            return Ok(buffer);
        }
        let interpolated_buffer = self.insert_node(
            buffer,
            node,
            DiscreteOperation::Interpolate { comp_to_space: required_interpolations },
            target.clone()
        );
        Ok(interpolated_buffer)
    }

    pub fn finish(self) -> DiscretePlan {
        DiscretePlan {
            nodes: self.nodes,
            buffers: self.buffers
        }
    }
}