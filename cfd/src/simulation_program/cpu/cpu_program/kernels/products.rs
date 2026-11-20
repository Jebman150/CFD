use crate::{execution_planner::execution_plan::BufferID, simulation_program::cpu::{cpu_execution_context::CPUExecutionContext, cpu_program::CPUKernel}};



pub struct DotProduct {
    input_a: BufferID,
    input_b: BufferID,
    output: BufferID,
}

impl DotProduct {
    pub fn new(inputs: &[BufferID], output: BufferID) -> Self {
        Self {
            input_a: *inputs.get(0).expect("Expected input a for element wise kernel!"),
            input_b: *inputs.get(1).expect("Expected input b for element wise kernel!"),
            output: output,
        }
    }
}

impl CPUKernel for DotProduct {
    fn execute(
        &self,
        context: &mut CPUExecutionContext
    ) -> anyhow::Result<()> {
        let a = context.get_buffer_ref(&self.input_a).clone();
        let b = context.get_buffer_ref(&self.input_b).clone();
        let output = context.get_buffer_mut(&self.output);

        output.components[0].fill(0.0);

        for (a_comp, b_comp) in a.components.iter().zip(b.components.iter()) {
            for ((a_val, b_val), out_val) in a_comp.iter().zip(b_comp.iter()).zip(output.components[0].iter_mut()) {
                *out_val += *a_val * *b_val;
            }
        }

        Ok(())
    }
}

pub struct MatrixVector {
    input_a: BufferID,
    input_b: BufferID,
    output: BufferID,
}

impl MatrixVector {
    pub fn new(inputs: &[BufferID], output: BufferID) -> Self {
        Self {
            input_a: *inputs.get(0).expect("Expected input a for element wise kernel!"),
            input_b: *inputs.get(1).expect("Expected input b for element wise kernel!"),
            output: output,
        }
    }
}

impl CPUKernel for MatrixVector {
    fn execute(
        &self,
        context: &mut CPUExecutionContext,
    ) -> anyhow::Result<()> {
        let a = context.get_buffer_ref(&self.input_a).clone();
        let b = context.get_buffer_ref(&self.input_b).clone();
        let output = context.get_buffer_mut(&self.output);

        assert_eq!(a.components.len(), 4);
        assert_eq!(b.components.len(), 2);
        assert_eq!(output.components.len(), 2);

        let [a00, a01, a10, a11] = a.components.as_slice() else {
            unreachable!()
        };

        let [vx, vy] = b.components.as_slice() else {
            unreachable!()
        };

        let [out_x, out_y] = output.components.as_mut_slice() else {
            unreachable!()
        };

        for i in 0..out_x.len() {
            out_x[i] = a00[i] * vx[i] + a01[i] * vy[i];
            out_y[i] = a10[i] * vx[i] + a11[i] * vy[i];
        }

        Ok(())
    }
}