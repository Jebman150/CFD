use std::collections::HashMap;

use crate::{discretization::discrete_plan::{BufferID, DiscreteNode, DiscreteOperation, DiscretePlan}, optimization::optimized_plan::{ElementwiseExpr, FusedOperation, StencilOperation}};

pub struct FusionContext<'a> {
    pub discrete_plan: &'a DiscretePlan,
    pub uses: &'a mut HashMap<BufferID, usize>,
    pub consumed: Vec<bool>,
    pub input_buffers: Vec<BufferID>,
}

impl FusionContext<'_> {
    fn build_expr(
        &mut self,
        buffer: BufferID,
    ) -> ElementwiseExpr {
        let Some(disc_buffer) = self.discrete_plan.buffers.get(&buffer)
        else {
            return self.external_input(buffer);
        };
        let Some((node_idx, producer)) = self.discrete_plan.nodes.iter().enumerate().find(|(_, n)| n.id == disc_buffer.producer)
        else {
            return self.external_input(buffer);
        };

        if !is_fusible(&producer.operation) {
            return self.external_input(buffer);
        }

        if self.uses[&buffer] != 1 {
            return self.external_input(buffer);
        }

        if self.consumed[node_idx] {
            return self.external_input(buffer);
        }

        self.consumed[node_idx] = true;

        self.build_operation(producer)
    }

    fn external_input(
        &mut self,
        buffer: BufferID,
    ) -> ElementwiseExpr {
        self.input_buffers.push(buffer);

        ElementwiseExpr::Input(buffer)
    }

    fn build_operation(
        &mut self,
        node: &DiscreteNode,
    ) -> ElementwiseExpr {
        match &node.operation {
            DiscreteOperation::Add => {
                let a = self.build_expr(node.input_buffers[0]);
                let b = self.build_expr(node.input_buffers[1]);

                ElementwiseExpr::Add(
                    Box::new(a),
                    Box::new(b),
                )
            }

            DiscreteOperation::Sub => {
                let a = self.build_expr(node.input_buffers[0]);
                let b = self.build_expr(node.input_buffers[1]);

                ElementwiseExpr::Sub(
                    Box::new(a),
                    Box::new(b),
                )
            }

            DiscreteOperation::Mul => {
                let a = self.build_expr(node.input_buffers[0]);
                let b = self.build_expr(node.input_buffers[1]);

                ElementwiseExpr::Mul(
                    Box::new(a),
                    Box::new(b),
                )
            }

            DiscreteOperation::Scale(factor) => {
                let input = self.build_expr(node.input_buffers[0]);

                ElementwiseExpr::Scale(
                    Box::new(input),
                    *factor,
                )
            }

            DiscreteOperation::Neg => {
                let input = self.build_expr(node.input_buffers[0]);

                ElementwiseExpr::Neg(Box::new(input))
            }

            DiscreteOperation::Interpolate { comp_to_space } => {
                ElementwiseExpr::Interpolate {
                    input: Box::new(
                        self.build_expr(node.input_buffers[0])
                    ),
                    target_space: comp_to_space.clone(),
                }
            }

            _ => unreachable!("Non-fusible operation"),
        }
    }

    pub fn build_fused_operation(
        &mut self,
        node: &DiscreteNode,
    ) -> FusedOperation {
        let stencil = match &node.operation {
            DiscreteOperation::Divergence => StencilOperation::Divergence,
            DiscreteOperation::Gradient => StencilOperation::Gradient,
            DiscreteOperation::Laplacian => StencilOperation::Laplacian,
            _ => return FusedOperation::FusedElementwise(self.build_operation(node)),
        };

        let Some(disc_buffer) = self.discrete_plan.buffers.get(&node.input_buffers[0])
        else {
            return FusedOperation::Stencil {
                operator: stencil,
                input: self.external_input(node.input_buffers[0])
            };
        };
        if disc_buffer.is_persistent {
            return FusedOperation::Stencil {
                operator: stencil,
                input: self.external_input(node.input_buffers[0])
            };
        }
        let Some((node_id, producer)) = self.discrete_plan.nodes.iter().enumerate().find(|(_, n)| n.id == disc_buffer.producer)
        else {
            return FusedOperation::Stencil {
                operator: stencil,
                input: self.external_input(node.input_buffers[0])
            };
        };

        self.consumed[node_id] = true;

        FusedOperation::Stencil {
            operator: stencil,
            input: self.build_operation(producer)
        }
    }
}

fn is_fusible(operation: &DiscreteOperation) -> bool {
    matches!(
        operation,
        DiscreteOperation::Add
            | DiscreteOperation::Sub
            | DiscreteOperation::Mul
            | DiscreteOperation::Scale(_)
            | DiscreteOperation::Neg
    )
}