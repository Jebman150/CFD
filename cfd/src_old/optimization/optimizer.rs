use std::collections::HashMap;

use crate::{discretization::discrete_plan::{BufferID, DiscreteOperation, DiscretePlan}, optimization::{optimized_plan::{FusedNode, FusedOperation, OptimizedPlan}, optimizer::fusion::FusionContext}};

mod fusion;

pub struct Optimizer<'a> {
    discrete_plan: &'a DiscretePlan,
    fused_nodes: Vec<FusedNode>,
    buffer_usage_count: HashMap<BufferID, usize>,
    active_buffers: Vec<BufferID>,
}

impl<'a> Optimizer<'a> {
    pub fn new(discrete_plan: &'a DiscretePlan) -> Self {
        Self {
            discrete_plan,
            fused_nodes: Vec::new(),
            buffer_usage_count: HashMap::new(),
            active_buffers: Vec::new(),
        }
    }

    pub fn optimize(&mut self) -> anyhow::Result<OptimizedPlan> {
        self.count_buffer_usage();
        self.fuse_nodes();
        self.collect_active_buffers();

        Ok(OptimizedPlan {
            nodes: std::mem::take(&mut self.fused_nodes),
            active_buffers: std::mem::take(&mut self.active_buffers),
        })
    }

    fn count_buffer_usage(&mut self) {
        for node in self.discrete_plan.nodes.iter() {
            for buffer in node.input_buffers.iter() {
                *self.buffer_usage_count.entry(*buffer).or_insert(0) += 1;
            }
        }
    }

    pub fn fuse_nodes(&mut self) {
        let mut consumed = vec![false; self.discrete_plan.nodes.len()];

        for (idx, node) in self.discrete_plan.nodes.iter().enumerate().rev() {
            if consumed[idx] {
                continue;
            }

            if let Some(operation) = FusedOperation::transform_non_fusable(&node.operation) {
                self.fused_nodes.push(FusedNode {
                    id: node.id,
                    operation,
                    input_buffers: node.input_buffers.clone(),
                    output_buffer: node.output_buffer,
                });

                continue;
            }

            let mut context = FusionContext {
                discrete_plan: self.discrete_plan,
                uses: &mut self.buffer_usage_count,
                consumed: std::mem::take(&mut consumed),
                input_buffers: Vec::new(),
            };

            context.consumed[idx] = true;

            let operation = context.build_fused_operation(node);

            consumed = context.consumed;

            self.fused_nodes.push(FusedNode {
                id: node.id,
                operation,
                input_buffers: context.input_buffers,
                output_buffer: node.output_buffer,
            });
        }

        self.fused_nodes = Vec::from_iter(std::mem::take(&mut self.fused_nodes).into_iter().rev());
    }

    fn collect_active_buffers(&mut self) {
        for node in self.fused_nodes.iter() {
            for b in node.input_buffers.iter() {
                self.active_buffers.push(*b);
            }
            self.active_buffers.push(node.output_buffer);
        }
    }
}