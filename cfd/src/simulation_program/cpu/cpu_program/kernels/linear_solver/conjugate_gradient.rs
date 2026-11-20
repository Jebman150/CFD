use std::sync::Arc;

use crate::{execution_planner::execution_plan::BufferID, maths::operators::OperatorNode, simulation_program::cpu::cpu_program::{CPUKernel, kernels::linear_solver::{LinearOperator, Stencil}}};


pub struct ConjugateGradient {
    dx: f32,
    dy: f32,

    rhs: BufferID,
    output: BufferID,
    operator: LinearOperator,
}

impl ConjugateGradient {
    pub fn new(dx: f32, dy: f32, inputs: &[BufferID], output: BufferID, operators: &Arc<OperatorNode>) -> Self {
        let stencil = Self::compile_operator_node(dx, dy, operators);
        let operator = LinearOperator {
            stencil,
            dx,
            dy,
        };

        Self {
            dx,
            dy,
            rhs: *inputs.get(0).expect("Expected input for conjugate gradient kernel!"),
            output,
            operator
        }
    }

    fn compile_operator_node(dx: f32, dy: f32, operators: &Arc<OperatorNode>) -> Stencil {
        match &**operators {
            OperatorNode::Field(..) => {
                return Stencil::identity();
            }
            OperatorNode::Divergence(..) => todo!(),
            OperatorNode::Laplacian(..) => {
                return Stencil::laplacian(dx, dy);
            }
            OperatorNode::Gradient(..) => todo!(),
            OperatorNode::Add(..) => todo!(),
            OperatorNode::Sub(..) => todo!(),
            OperatorNode::Neg(..) => todo!(),
            OperatorNode::Scale(.., _) => todo!(),
        }
    }
}

impl CPUKernel for ConjugateGradient {
    fn execute(
        &self,
        context: &mut crate::simulation_program::cpu::cpu_execution_context::CPUExecutionContext
    ) -> anyhow::Result<()> {
        let rhs = context.get_buffer_ref(&self.rhs).clone();
        let output_bc = context.get_boundary_conditions(&self.output).map(|c| c.clone());
        let output = context.get_buffer_mut(&self.output);

        let nx = output.dimensions[0][0];
        let ny = output.dimensions[0][1];
        let x = &mut output.components[0];

        let mut ap: Vec<f32> = vec![0.0; x.len()];
        self.operator.apply(&x, &mut ap, nx, ny, output_bc.as_ref());
        let mut r: Vec<f32> = rhs.components[0].iter().zip(ap.iter()).map(|(r, ap)| r - ap).collect();
        let mut p: Vec<f32> = r.clone();
        for i in 0..100 {
            self.operator.apply(&p, &mut ap, nx, ny, output_bc.as_ref());

            let pap = dot(&p, &ap);
            let r_old = dot(&r, &r);
            let alpha = r_old / pap;

            for i in 0..x.len() {
                x[i] += alpha * p[i];
                r[i] -= alpha * ap[i];
            }

            let beta = dot(&r, &r) / r_old;
            for i in 0..p.len() {
                p[i] = r[i] + beta*p[i];
            }
        }

        Ok(())
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(a, b)| a * b).sum()
}