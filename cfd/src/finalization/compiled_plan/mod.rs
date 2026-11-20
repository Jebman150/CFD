use crate::finalization::compiled_plan::{data::CompiledBuffer, memory::MemoryPlan};

mod memory;
mod data;

pub mod compiler;

pub struct CompiledPlan {
    // Execution
    //pub operations: Vec<CompiledOperation>,
    //pub operands: Vec<CompiledBufferID>,
    //pub stages: Vec<ExecutionStage>,

    // Data
    pub buffers: Vec<CompiledBuffer>,

    // Memory
    pub memory: MemoryPlan,

    // Boundary handling
    //pub boundaries: BoundaryPlan,

    // External interface
    //pub inputs: Vec<ExternalInput>,
    //pub outputs: Vec<ExternalOutput>,
}

/*
pub struct CompiledOperation {
    pub kernel: KernelID,
    pub inputs: Range<u32>,
    pub output: CompiledBufferID,
    pub params: KernelParameters,
}
*/