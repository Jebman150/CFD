use std::sync::atomic::{AtomicU64, Ordering};

use crate::global_id;

global_id!(CompiledBufferID);

pub struct CompiledBuffer {
    pub id: CompiledBufferID,
    pub full_element_count: usize,
    pub components: Vec<CompiledComponent>,
}

pub struct CompiledComponent {
    pub shape: [usize; 2],
}

