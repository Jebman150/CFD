use std::{collections::HashMap, fs, sync::{Arc, atomic::{AtomicU64, Ordering}}};

use crate::{discretization::discrete_plan::Axis, maths::{boundary_conditions::BoundaryConditionDef, datatypes::{FieldID, ValueType}, expressions::StorageType, operators::OperatorNode}};


static NEXT_BUFFER_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, PartialEq, Eq, Clone, Copy, Hash)]
pub struct BufferID(pub usize);

impl BufferID {
    pub fn new() -> Self {
        Self(NEXT_BUFFER_ID.fetch_add(1, Ordering::Relaxed) as usize)
    }
}

static NEXT_NODE_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, PartialEq, Eq, Clone, Copy, Hash)]
pub struct NodeID(pub usize);

impl NodeID {
    pub fn new() -> Self {
        Self(NEXT_NODE_ID.fetch_add(1, Ordering::Relaxed) as usize)
    }
}

#[derive(Debug)]
pub struct DerivativeTerm {
    pub component: usize,
    pub axis: Axis,
}

#[derive(Debug)]
pub struct DerivativeComponent {
    pub terms: Vec<DerivativeTerm>,
}

macro_rules! derivative_scheme {
    (
        $value_type:ident {
            $(
                $(
                    $component:literal/$axis:ident
                ),+
            );*
            $(,)?
        }
    ) => {
        (
            ValueType::$value_type,
            vec![
                $(
                    DerivativeComponent {
                        terms: vec![
                            $( 
                                DerivativeTerm {
                                    component: $component,
                                    axis: derivative_scheme!(@axis $axis),
                                },
                            )+
                        ],
                    },
                )*
            ],
        )
    };

    (@axis dx) => { Axis::X };
    (@axis dy) => { Axis::Y };
}

#[derive(Debug, Clone, PartialEq)]
pub enum Operation {
    Input(FieldID),
    Divergence,
    Laplacian,
    Gradient,

    SolvePDE(Arc<OperatorNode>),
    TimeIntegrator(FieldID),
    Assign,

    Add,
    Sub,
    Mul,

    Scale(f32),
    Neg
}

impl Operation {
    pub fn get_derivative_scheme(&self) -> HashMap<ValueType, Vec<DerivativeComponent>> {
        match self {
            Operation::Gradient => HashMap::from_iter([
                derivative_scheme! {
                    Scalar {
                        0/dx;
                        0/dy
                    }
                },
                derivative_scheme!(
                    Vector {
                        0/dx;
                        0/dy;
                        1/dx;
                        1/dy
                    }
                )
            ]),
            Operation::Divergence => HashMap::from_iter([
                derivative_scheme!(
                    Vector {
                        0/dx, 1/dy
                    }
                )
            ]),
            _ => panic!("Op {:?} is not a derivative scheme", self)
        }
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
    pub id: NodeID,
    pub input_buffers: Vec<BufferID>,
    pub operation: Operation,
    pub output_buffer: BufferID,
}

#[derive(Debug)]
pub struct ExecutionPlan {
    pub nodes: Vec<PlannedNode>,
    pub buffers: HashMap<BufferID, BufferAllocation>,
    pub boundary_conditions: HashMap<BufferID, Box<dyn BoundaryConditionDef>>,
    pub global_inputs: HashMap<FieldID, BufferID>,
}

impl ExecutionPlan {
    pub fn new() -> Self {
        Self {
            nodes: Vec::new(),
            buffers: HashMap::new(),
            boundary_conditions: HashMap::new(),
            global_inputs: HashMap::new(),
        }
    }

    pub fn add_node_fixed_output(&mut self, output_buffer: BufferID, operation: Operation, inputs: Vec<BufferID>) {
        let id = NodeID(NEXT_NODE_ID.fetch_add(1, Ordering::Relaxed) as usize);
        tracing::info!("Added with fixed output buffer {:?}", self.buffers.get(&output_buffer).unwrap().storage_type);

        for b in inputs.iter() {
            self.update_buffer_access(b);
        }


        self.nodes.push(PlannedNode {
            id,
            operation,
            input_buffers: inputs,
            output_buffer
        });
    }

    pub fn add_node(&mut self, value_type: ValueType, operation: Operation, inputs: Vec<BufferID>, storage_type: StorageType) -> BufferID {
        let id = NodeID(NEXT_NODE_ID.fetch_add(1, Ordering::Relaxed) as usize);

        for b in inputs.iter() {
            self.update_buffer_access(b);
        }

        let output_buffer_id = self.add_buffer(id, value_type, storage_type);
        self.nodes.push(PlannedNode {
            id,
            operation,
            input_buffers: inputs,
            output_buffer: output_buffer_id
        });
        output_buffer_id
    }

    fn update_buffer_access(&mut self, buffer_id: &BufferID) {
        let Some(entry) = self.buffers.get_mut(buffer_id) else {
            panic!("No input buffer (id {}) found!", buffer_id.0);
        };

        entry.last_use = self.nodes.len();
    }

    fn add_buffer(&mut self, producer: NodeID, value_type: ValueType, storage_type: StorageType) -> BufferID {
        let buffer_id = BufferID::new();

        self.buffers.insert(
            buffer_id,
            BufferAllocation {
                buffer_id,
                producer,
                value_type,
                first_use: self.nodes.len(),
                last_use: self.nodes.len(),
                storage_type,
            }
        );
        buffer_id
    }

    pub fn add_boundary_condition(&mut self, buffer_id: &BufferID, condition: Box<dyn BoundaryConditionDef>) {
        self.boundary_conditions.insert(*buffer_id, condition);
    }
}

impl crate::logging::Dottable for ExecutionPlan {
    fn to_dot(&self, path: &str) {
        use std::fmt::Write;
        let mut dot = String::new();

        writeln!(&mut dot, "digraph ExecutionPlan {{").unwrap();
        writeln!(&mut dot, "    rankdir=TB;").unwrap();
        writeln!(&mut dot, "    node [fontname=\"Helvetica\"];").unwrap();

        for node in &self.nodes {
            let label = format!(
                "Node {}\\n{:?}",
                node.id.0, node.operation
            );

            writeln!(
                &mut dot,
                "    node_{} [shape=box, style=filled, fillcolor=lightblue, label=\"{}\"];",
                node.id.0,
                label
            ).unwrap();
        }

        for buffer in self.buffers.values() {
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
                    node.id.0
                ).unwrap();
            }
            writeln!(
                &mut dot,
                "    node_{} -> buffer_{};",
                node.id.0,
                node.output_buffer.0
            ).unwrap();
        }

        writeln!(&mut dot, "}}").unwrap();

        fs::write(path, dot).expect("Failed to write execution plan");
        tracing::info!("Wrote execution plan dot to {}", path);
    }
}


impl Default for ExecutionPlan {
    fn default() -> Self {
        Self::new()
    }
}

fn parse_storage_type(ty: &StorageType) -> String {
    match ty {
        StorageType::Temporary => format!("Temporary"),
        StorageType::Persistent { label } => format!("Persistent label: {}", label),
    }
}