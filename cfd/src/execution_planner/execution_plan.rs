use std::{fs, sync::atomic::{AtomicU64, Ordering}};

use crate::{execution_planner::execution_graph::{NodeID, Operation}, maths::{datatypes::ValueType, expressions::StorageType}};


static NEXT_BUFFER_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, PartialEq, Eq, Clone, Copy, Hash)]
pub struct BufferID(pub usize);

impl BufferID {
    pub fn new() -> Self {
        Self(NEXT_BUFFER_ID.fetch_add(1, Ordering::Relaxed) as usize)
    }
}

#[derive(Debug)]
pub struct BufferAllocation {
    pub buffer_id: BufferID,
    pub producer: NodeID,
    pub value_type: ValueType,
    pub first_use: usize,
    pub last_use: usize,
    pub storage_type: StorageType,
}

#[derive(Debug, Clone)]
pub struct PlannedNode {
    pub node_id: NodeID,
    pub input_buffers: Vec<BufferID>,
    pub operation: Operation,
    pub output_buffer: BufferID,
}

#[derive(Debug)]
pub struct ExecutionPlan {
    pub nodes: Vec<PlannedNode>,
    pub buffers: Vec<BufferAllocation>,
}

impl ExecutionPlan {
    pub fn to_dot(&self, path: &str) {
        use std::fmt::Write;
        let mut dot = String::new();

        writeln!(&mut dot, "digraph ExecutionPlan {{").unwrap();
        writeln!(&mut dot, "    rankdir=TB;").unwrap();
        writeln!(&mut dot, "    node [fontname=\"Helvetica\"];").unwrap();

        for node in &self.nodes {
            let label = format!(
                "Node {}\\n{:?}",
                node.node_id.0, node.operation
            );

            writeln!(
                &mut dot,
                "    node_{} [shape=box, style=filled, fillcolor=lightblue, label=\"{}\"];",
                node.node_id.0,
                label
            ).unwrap();
        }

        for buffer in &self.buffers {
            let label = format!(
                "Buffer {}\\nfirst_use: {}\\nlast_use: {}\\ntype:{}",
                buffer.buffer_id.0,
                buffer.first_use,
                buffer.last_use,
                parse_storage_type(&buffer.storage_type)
            );

            writeln!(
                &mut dot,
                "    buffer_{} [shape=ellipse, style=filled, fillcolor=lightyellow, label=\"{}\"];",
                buffer.buffer_id.0,
                label
            ).unwrap();
        }

        for node in &self.nodes {
            for buffer in &node.input_buffers {
                writeln!(
                    &mut dot,
                    "    buffer_{} -> node_{};",
                    buffer.0,
                    node.node_id.0
                ).unwrap();
            }
            writeln!(
                &mut dot,
                "    node_{} -> buffer_{};",
                node.node_id.0,
                node.output_buffer.0
            ).unwrap();
        }

        writeln!(&mut dot, "}}").unwrap();

        fs::write(path, dot).expect("Failed to write execution plan");
        tracing::info!("Wrote execution plan dot to {}", path);
    }
}

fn parse_storage_type(ty: &StorageType) -> String {
    match ty {
        StorageType::Temporary => format!("Temporary"),
        StorageType::Persistent { label } => format!("Persistent label: {}", label),
    }
}