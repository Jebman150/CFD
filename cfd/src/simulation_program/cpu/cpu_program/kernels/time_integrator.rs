use crate::{execution_planner::execution_plan::BufferID, simulation_program::cpu::cpu_program::CPUKernel};



pub struct ForwardEuler {
    dt: f32,

    rhs: BufferID,
    buffer: BufferID,
}

impl ForwardEuler {
    pub fn new(dt: f32, inputs: &[BufferID], output: BufferID) -> Self {
        Self {
            dt,
            rhs: *inputs.get(0).expect("Expected input for time integrator kernel!"),
            buffer: output,
        }
    }
}

impl CPUKernel for ForwardEuler {
    fn execute(
        &self,
        context: &mut crate::simulation_program::cpu::cpu_execution_context::CPUExecutionContext
    ) -> anyhow::Result<()> {
        let rhs = context.get_buffer_ref(&self.rhs).clone();
        let buffer = context.get_buffer_mut(&self.buffer);

        for (rhs_comp, buffer_comp) in rhs.components.iter().zip(buffer.components.iter_mut()) {
            for (rhs_val, buffer_val) in rhs_comp.iter().zip(buffer_comp.iter_mut()) {
                *buffer_val += self.dt * rhs_val;
            }
        }

        Ok(())
    }
}