use crate::{execution_planner::execution_plan::BufferID, simulation_program::cpu::cpu_program::CPUKernel};

#[derive(Clone, Copy)]
pub enum UnaryOp {
    Identity,
    Scale(f32),
    Neg
}

impl UnaryOp {
    fn apply(self, a: f32) -> f32 {
        match self {
            Self::Identity => a,
            Self::Scale(factor) => a*factor,
            Self::Neg => -a,
        }
    }
}

pub struct ElementwiseUnaryKernel {
    op: UnaryOp,
    input: BufferID,
    output: BufferID,
}

impl ElementwiseUnaryKernel {
    pub fn new(inputs: &[BufferID], output: BufferID, op: UnaryOp) -> Self {
        Self {
            op,
            input: *inputs.get(0).expect("Expected input for element wise unary kernel!"),
            output: output,
        }
    }
}

impl CPUKernel for ElementwiseUnaryKernel {
    fn execute(
        &self,
        context: &mut crate::simulation_program::cpu::cpu_execution_context::CPUExecutionContext
    ) -> anyhow::Result<()> {
        let input = context.get_buffer_ref(&self.input).clone();
        let output = context.get_buffer_mut(&self.output);

        for (in_comp, out_comp) in input.components.iter().zip(output.components.iter_mut()) {
            for (in_val, out_val) in in_comp.iter().zip(out_comp.iter_mut()) {
                *out_val = self.op.apply(*in_val);
            }
        }
        Ok(())
    }
}