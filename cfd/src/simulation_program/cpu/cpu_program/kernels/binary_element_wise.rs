use crate::{execution_planner::execution_plan::BufferID, simulation_program::cpu::cpu_program::CPUKernel};

#[derive(Clone, Copy)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
}

impl BinaryOp {
    fn apply(self, a: f32, b: f32) -> f32 {
        match self {
            Self::Add => a + b,
            Self::Sub => a - b,
            Self::Mul => a * b,
        }
    }
}

pub struct ElementwiseBinaryKernel {
    op: BinaryOp,
    input_a: BufferID,
    input_b: BufferID,
    output: BufferID,
}

impl ElementwiseBinaryKernel {
    pub fn new(inputs: &[BufferID], output: BufferID, op: BinaryOp) -> Self {
        Self {
            op,
            input_a: *inputs.get(0).expect("Expected input a for element wise kernel!"),
            input_b: *inputs.get(1).expect("Expected input b for element wise kernel!"),
            output: output,
        }
    }
}

impl CPUKernel for ElementwiseBinaryKernel {
    fn execute(
        &self,
        context: &mut crate::simulation_program::cpu::cpu_execution_context::CPUExecutionContext
    ) -> anyhow::Result<()> {
        let a = context.get_buffer_ref(&self.input_a).clone();
        let b = context.get_buffer_ref(&self.input_b).clone();
        let output = context.get_buffer_mut(&self.output);

        for ((a_comp, b_comp), out_comp) in a.components.iter().zip(b.components.iter()).zip(output.components.iter_mut()) {
            for ((a_val, b_val), out_val) in a_comp.iter().zip(b_comp.iter()).zip(out_comp.iter_mut()) {
                *out_val = self.op.apply(*a_val, *b_val);
            }
        }
        Ok(())
    }
}