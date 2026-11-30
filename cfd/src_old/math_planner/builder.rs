use std::{collections::HashMap, sync::Arc};


use crate::{execution_plan::{PlanBuilder, ValueID, VariableID}, math_planner::{math_plan::{MathOp, MathPlan, MathTy}}, maths::{boundary_conditions::BoundaryConditionDef, datatypes::{FieldID, ValueType}, equations::{EquationDef, EquationLhs}, expressions::{ExprKind, ExprNode, Expression, StorageType}}};



pub struct GraphBuilder {
    builder: PlanBuilder<MathOp, MathTy>,
    value_map: HashMap<usize, ValueID>,

    variables: HashMap<String, VariableID>,
    field_vars: HashMap<FieldID, VariableID>,
}

impl GraphBuilder {
    pub fn new() -> Self {
        Self {
            builder: PlanBuilder::new(),
            value_map: HashMap::new(),

            variables: HashMap::new(),
            field_vars: HashMap::new(),
        }
    }

    pub fn compile(
        &mut self,
        expressions: &[&dyn Expression],
        equations: &[&dyn EquationDef],
        boundary_conditions: &[Box<dyn BoundaryConditionDef>],
    ) -> anyhow::Result<MathPlan> {
        tracing::warn!("TODO GraphBuilder: Not all options return gracefully with an error.");

        tracing::info!("Compiling {} expressions into math plan...", expressions.len());
        for expr in expressions {
            let output_value = self.compile_expr_node(expr.get_inner())?;
            if let StorageType::Persistent{ label } = expr.get_storage_type() {
                let output_var = self.builder.init_variable(output_value)?;
                self.variables.insert(label.clone(), output_var);
            }
        }

        tracing::info!("Compiling {} equations into execution plan...", equations.len());
        for eq in equations {
            let rhs_in = self.compile_expr_node(eq.get_rhs())?;
            match eq.get_lhs() {
                EquationLhs::TimeDerivative { field_id } => {
                    self.builder.operator_assign(
                        MathOp::TimeIntegrator,
                        vec![rhs_in],
                        eq.get_value_type().into(),
                        *self.field_vars.get(field_id).unwrap()
                    )?;
                },

                EquationLhs::DiffOperator { node, field_id } => {
                    self.builder.operator_assign(
                        MathOp::SolvePDE(node.clone()),
                        vec![rhs_in],
                        eq.get_value_type().into(),
                        *self.field_vars.get(field_id).unwrap()
                    );
                },

                EquationLhs::Assignment { field_id } => {
                    self.builder.operator_assign(
                        MathOp::Assign,
                        vec![rhs_in],
                        eq.get_value_type().into(),
                        *self.field_vars.get(field_id).unwrap()
                    );
                },
            }
        }

        tracing::info!("Compiling {} boundary conditions into execution plan...", boundary_conditions.len());
        for _ in boundary_conditions {
            tracing::warn!("TODO GraphBuilder: Boundary conditions");
            // self.plan.add_boundary_condition(&bc.get_id(), bc.clone());
            // tracing::info!("Added boundary condition for {}", bc.get_id().0);
        }

        tracing::info!("All expression have been compiled successfully. Validating integrity of math plan...");
        let result = std::mem::replace(&mut self.builder, PlanBuilder::new());
        result.finish()
    }

    fn compile_expr_node(
        &mut self,
        expr: &Arc<ExprNode>,
    ) -> anyhow::Result<ValueID> {
        let key = Arc::as_ptr(expr) as usize;

        if let Some(id) = self.value_map.get(&key) {
            return Ok(*id);
        }

        let (operation, inputs, output_ty) = match &expr.kind {
            ExprKind::Field(id, label) => {
                tracing::info!("Found input operation for field id ({}).", id.0);
                let (var, value) = self.builder.add_variable(expr.value_type.into());
                self.variables.insert(label.to_string(), var);
                self.field_vars.insert(*id, var);
                return Ok(value);
            }

            ExprKind::Divergence(input) => self.compile_unary("divergence", MathOp::Divergence, input, expr.value_type)?,
            ExprKind::Laplacian(input) => self.compile_unary("laplacian", MathOp::Laplacian, input, expr.value_type)?,
            ExprKind::Gradient(input) => self.compile_unary("gradient", MathOp::Gradient, input, expr.value_type)?,

            ExprKind::Neg(input) => self.compile_unary("negation", MathOp::Neg, input, expr.value_type)?,
            ExprKind::Scale(input, factor) => self.compile_unary("scaling", MathOp::Scale(*factor), input, expr.value_type)?,
            ExprKind::Add(lhs, rhs) => self.compile_binary("adding", MathOp::Add, lhs, rhs, expr.value_type)?,
            ExprKind::Sub(lhs, rhs) => self.compile_binary("subtracting", MathOp::Sub, lhs, rhs, expr.value_type)?,
            ExprKind::Mul(lhs, rhs) => self.compile_binary("multiplying", MathOp::Mul, lhs, rhs, expr.value_type)?
        };

        let value_id = self.builder.add_operation(
            operation,
            inputs,
            output_ty
        )?;

        tracing::info!("Added node with output {:?}", value_id);

        self.value_map.insert(key, value_id);

        Ok(value_id)
    }

    fn compile_unary(
        &mut self,
        name: &str,
        operation: MathOp,
        input: &Arc<ExprNode>,
        ty: ValueType,
    ) -> anyhow::Result<(MathOp, Vec<ValueID>, MathTy)> {
        let input_id = self.compile_expr_node(input)?;

        tracing::info!(
            "Found {} operation from node ({}).",
            name,
            input_id.0
        );

        Ok((operation, vec![input_id], ty.into()))
    }

    fn compile_binary(
        &mut self,
        name: &str,
        operation: MathOp,
        lhs: &Arc<ExprNode>,
        rhs: &Arc<ExprNode>,
        ty: ValueType,
    ) -> anyhow::Result<(MathOp, Vec<ValueID>, MathTy)> {
        let lhs_id = self.compile_expr_node(lhs)?;
        let rhs_id = self.compile_expr_node(rhs)?;

        tracing::info!(
            "Found {} operation of nodes ({}) and ({}).",
            name,
            lhs_id.0,
            rhs_id.0
        );

        Ok((operation, vec![lhs_id, rhs_id], ty.into()))
    }
}