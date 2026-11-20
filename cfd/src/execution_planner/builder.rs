use std::{collections::HashMap, sync::Arc};


use crate::{execution_planner::execution_plan::{BufferID, ExecutionPlan, Operation}, maths::{boundary_conditions::BoundaryConditionDef, equations::{EquationDef, EquationLhs}, expressions::{ExprKind, ExprNode, Expression, StorageType}}};



pub struct GraphBuilder {
    plan: ExecutionPlan,
    node_map: HashMap<usize, BufferID>,
}

impl GraphBuilder {
    pub fn new() -> Self {
        Self {
            plan: ExecutionPlan::new(),
            node_map: HashMap::new(),
        }
    }
    
    fn compile_expr_node(
        &mut self,
        expr: &Arc<ExprNode>,
    ) -> BufferID {
        let key = Arc::as_ptr(expr) as usize;

        if let Some(id) = self.node_map.get(&key) {
            return *id;
        }

        let mut storage_type = StorageType::Temporary; 

        let (operation, inputs) = match &expr.kind {
            ExprKind::Field(id, label) => {
                tracing::info!("Found input operation for field id ({}).", id.0);
                storage_type = StorageType::Persistent { label: label.to_string() };
                tracing::info!("Creating buffer with label {}", label);
                (Operation::Input(*id), vec![])
            }

            ExprKind::Divergence(input) => self.compile_unary("divergence", Operation::Divergence, input),
            ExprKind::Laplacian(input) => self.compile_unary("laplacian", Operation::Laplacian, input),
            ExprKind::Gradient(input) => self.compile_unary("gradient", Operation::Gradient, input),

            ExprKind::Neg(input) => self.compile_unary("negation", Operation::Neg, input),
            ExprKind::Scale(input, factor) => self.compile_unary("scaling", Operation::Scale(*factor), input),
            ExprKind::Add(lhs, rhs) => self.compile_binary("adding", Operation::Add, lhs, rhs),
            ExprKind::Sub(lhs, rhs) => self.compile_binary("subtracting", Operation::Sub, lhs, rhs),
            ExprKind::Mul(lhs, rhs) => self.compile_binary("multiplying", Operation::Mul, lhs, rhs)
        };

        let output_buffer_id = self.plan.add_node(expr.value_type, operation.clone(), inputs, storage_type);
        tracing::info!("Added with output buffer ({})", output_buffer_id.0);

        self.node_map.insert(key, output_buffer_id);

        if let Operation::Input(id) = &operation {
            self.plan.global_inputs.insert(*id, output_buffer_id);
        }

        output_buffer_id
    }

    

    pub fn compile(
        &mut self,
        expressions: &[&dyn Expression],
        equations: &[&dyn EquationDef],
        boundary_conditions: &[Box<dyn BoundaryConditionDef>],
    ) -> ExecutionPlan {
        tracing::info!("Compiling {} expressions into execution plan...", expressions.len());
        for expr in expressions {
            let out = self.compile_expr_node(expr.get_inner());

            self.plan.buffers.iter_mut()
                .find(|(id, _)| **id == out)
                .map(|(_, buffer)| buffer.storage_type = expr.get_storage_type().clone());
        }
        tracing::info!("Compiling {} equations into execution plan...", equations.len());
        let mut required_boundary_conditions = Vec::new();
        for eq in equations {
            let rhs_in = self.compile_expr_node(eq.get_rhs());
            match eq.get_lhs() {
                EquationLhs::TimeDerivative { field_id } => {
                    self.plan.add_node_fixed_output(
                        *self.plan.global_inputs.get(field_id).expect("Could not find buffer for field id!"),
                        Operation::TimeIntegrator(*field_id),
                        vec![rhs_in]
                    );
                },

                EquationLhs::DiffOperator { node, field_id } => {
                    let output = *self.plan.global_inputs.get(field_id).expect("Could not find buffer for field id!");
                    self.plan.add_node_fixed_output(
                        output,
                        Operation::SolvePDE(node.clone()),
                        vec![rhs_in]
                    );

                    required_boundary_conditions.push((field_id, output));
                },

                EquationLhs::Assignment { field_id } => {
                    let output = *self.plan.global_inputs.get(field_id).expect("Could not find buffer for field id!");
                    self.plan.add_node_fixed_output(
                        output,
                        Operation::Assign,
                        vec![rhs_in]
                    );
                },
            }
        }

        tracing::info!("Compiling {} boundary conditions into execution plan...", boundary_conditions.len());
        for bc in boundary_conditions {
            let buffer = self.plan.global_inputs.get(&bc.get_id()).expect("Could not find buffer for field id!").clone();
            self.plan.add_boundary_condition(&buffer, bc.clone());
            tracing::info!("Added boundary condition for {}", buffer.0);
        }

        tracing::info!("All expression have been compiled successfully and the graph has been build.");
        std::mem::take(&mut self.plan)
    }

    fn compile_unary(
        &mut self,
        name: &str,
        operation: Operation,
        input: &Arc<ExprNode>,
    ) -> (Operation, Vec<BufferID>) {
        let input_id = self.compile_expr_node(input);

        tracing::info!(
            "Found {} operation from node ({}).",
            name,
            input_id.0
        );

        (operation, vec![input_id])
    }

    fn compile_binary(
        &mut self,
        name: &str,
        operation: Operation,
        lhs: &Arc<ExprNode>,
        rhs: &Arc<ExprNode>,
    ) -> (Operation, Vec<BufferID>) {
        let lhs_id = self.compile_expr_node(lhs);
        let rhs_id = self.compile_expr_node(rhs);

        tracing::info!(
            "Found {} operation of nodes ({}) and ({}).",
            name,
            lhs_id.0,
            rhs_id.0
        );

        (operation, vec![lhs_id, rhs_id])
    }
}