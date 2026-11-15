use std::{collections::HashMap, sync::Arc};

use crate::{execution_planner::{execution_graph::{ExecutionGraph, NodeID, Operation}, execution_plan::{BufferAllocation, BufferID, ExecutionPlan, PlannedNode}}, maths::{equations::EquationDef, expressions::{ExprNode, Expression, StorageType}}};



pub struct GraphBuilder {
    graph: ExecutionGraph,
    node_map: HashMap<usize, NodeID>,
}

impl GraphBuilder {
    pub fn new() -> Self {
        Self {
            graph: ExecutionGraph::new(),
            node_map: HashMap::new(),
        }
    }
    
    fn compile_expr_node(
        &mut self,
        expr: &Arc<ExprNode>,
    ) -> NodeID {
        let key = Arc::as_ptr(expr) as usize;

        if let Some(id) = self.node_map.get(&key) {
            return *id;
        }

        let mut output = StorageType::Temporary; 

        let (operation, inputs) = match expr.as_ref() {
            ExprNode::Field(id, val_type, label) => {
                tracing::info!("Found input operation for field id ({}) of type {:?}.", id.0, val_type);
                output = StorageType::Persistent { label: label.to_string() };
                (Operation::Input(*id, *val_type), vec![])
            }

            ExprNode::Divergence(input) => {
                let input_id = self.compile_expr_node(input);

                tracing::info!("Found divergence operation from node ({}).", input_id.0);

                (Operation::Divergence, vec![input_id])
            }

            ExprNode::Laplacian(input) => {
                let input_id = self.compile_expr_node(input);

                tracing::info!("Found laplacian operation from node ({}).", input_id.0);

                (Operation::Laplacian, vec![input_id])
            }

            ExprNode::Gradient(input) => {
                let input_id = self.compile_expr_node(input);

                tracing::info!("Found gradient operation from node ({}).", input_id.0);

                (Operation::Gradient, vec![input_id])
            }
        };

        let id = self.graph.add_node(operation, inputs, output);
        tracing::info!("Added as node ({})", id.0);

        self.node_map.insert(key, id);

        id
    }

    pub fn compile(
        &mut self,
        expressions: &[&dyn Expression],
        equations: &[&dyn EquationDef]
    ) -> ExecutionPlan {
        tracing::info!("Compiling {} expressions into execution plan...", expressions.len());
        for expr in expressions {
            let out = self.compile_expr_node(expr.get_inner());
            self.graph.nodes.iter_mut()
                .find(|n| n.id == out)
                .map(|node| node.output_type = expr.get_output_type().clone());
        }
        tracing::info!("Compiling {} equations into execution plan...", expressions.len());
        for eq in equations {
            let out = self.compile_expr_node(eq.get_rhs());
            self.graph.add_node(
                Operation::TimeIntegrator(eq.get_dependent_field(), eq.get_value_type()),
                vec![out],
                StorageType::Temporary
            );
        }

        tracing::info!("All expression have been compiled successfully and the graph has been build. Proceeding with buffer allocation extraction.");
        self.plan_execution()
    }

    fn plan_execution(&self) -> ExecutionPlan {
        let mut buffers: Vec<BufferAllocation> = Vec::new();
        let mut nodes: Vec<PlannedNode> = Vec::new();
        let mut field_id_to_buffer = HashMap::new();
        for (i, n) in self.graph.nodes.iter().enumerate() {
            tracing::info!("Processing node ({}), {}th in order.", n.id.0, i);
            let mut input_buffers = Vec::new();
            for input in n.inputs.iter() {
                let source = buffers.iter_mut()
                    .find(|b| b.producer == *input)
                    .expect(&format!("No producer {} found for node {}", input.0, n.id.0));

                source.last_use = i;
                input_buffers.push(source.buffer_id);
                tracing::info!("Found buffer allocation for input ({}) with buffer id ({}).", input.0, source.buffer_id.0);
            }
            if let Operation::TimeIntegrator(field_id, _) = n.operation {
                nodes.push(PlannedNode {
                    node_id: n.id,
                    input_buffers,
                    operation: n.operation.clone(),
                    output_buffer: *field_id_to_buffer.get(&field_id).expect("Expected buffer to store"),
                });
                continue;
            };
            let buffer_id = BufferID::new();
            buffers.push(BufferAllocation {
                buffer_id: buffer_id,
                producer: n.id,
                value_type: n.operation.get_output_type(),
                first_use: i,
                last_use: i,
                storage_type: n.output_type.clone(),
            });
            tracing::info!("Created new buffer allocation with buffer id ({}).", buffer_id.0);

            nodes.push(PlannedNode {
                node_id: n.id,
                input_buffers,
                operation: n.operation.clone(),
                output_buffer: buffer_id
            });

            if let Operation::Input(field_id,_ ) = &n.operation {
                field_id_to_buffer.insert(field_id, buffer_id);
            }

            tracing::info!("Node ({}) has been planned successfully.", n.id.0);
        }

        tracing::info!("Buffer allocation extraction completed. Returning with compiled execution plan.");
        ExecutionPlan {
            nodes,
            buffers,
        }
    }

    pub fn print_graph(&self) {
        self.graph.print();
    }
}