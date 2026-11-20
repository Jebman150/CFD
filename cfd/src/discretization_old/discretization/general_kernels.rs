use crate::{execution_planner::execution_plan::BufferID, simulation_program::cpu::{cpu_execution_context::FieldData, cpu_program::CPUKernel}};





pub struct InnerProductKernel {

    input_a: BufferID,
    input_b: BufferID,
    output: BufferID,
}

impl InnerProductKernel {
    fn execute_lhs_vector(&self, context: &mut crate::simulation_program::cpu::cpu_execution_context::CPUExecutionContext, x_a: &[f32], y_a: &[f32]) {
        match context.get_buffer_ref(&self.input_b).clone() {
            FieldData::Vector([x_b, y_b]) => {
                let FieldData::Scalar(output) = context.get_buffer_mut(&self.output) else { panic!() };
                
            }
        }
    }
}

impl CPUKernel for InnerProductKernel {
    fn execute(
        &self,
        context: &mut crate::simulation_program::cpu::cpu_execution_context::CPUExecutionContext
    ) -> anyhow::Result<()> {
        match context.get_buffer_ref(&self.input_a).clone() {
            FieldData::Scalar(items) => panic!(),
            FieldData::Vector([x, y]) => self.execute_lhs_vector(context, x, y),
            FieldData::Matrix(_) => todo!(),
        }
    }
}