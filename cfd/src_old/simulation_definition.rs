use crate::maths::{boundary_conditions::BoundaryConditionDef, equations::EquationDef, expressions::Expression};

#[macro_export]
macro_rules! definition {
    (
        expressions: [$($expr:expr),* $(,)?],
        equations: [$($equ:expr),* $(,)?] $(,)?
    ) => {
        SimulationDefinition::new(
            vec![$(Box::new($expr)),*],
            vec![$(Box::new($equ)),*],
            vec![],
        )
    };

    (
        expressions: [$($expr:expr),* $(,)?],
        equations: [$($equ:expr),* $(,)?] $(,)?,
        boundary_conditions: [$($bc:expr),* $(,)?] $(,)?
    ) => {
        SimulationDefinition::new(
            vec![$(Box::new($expr)),*],
            vec![$(Box::new($equ)),*],
            vec![$(Box::new($bc)),*],
        )
    };
}

pub struct SimulationDefinition {
    expressions: Vec<Box<dyn Expression>>,
    equations: Vec<Box<dyn EquationDef>>,
    boundary_conditions: Vec<Box<dyn BoundaryConditionDef>>,
}

impl SimulationDefinition {
    pub fn new(expressions: Vec<Box<dyn Expression>>, equations: Vec<Box<dyn EquationDef>>, boundary_conditions: Vec<Box<dyn BoundaryConditionDef>>) -> Self {
        Self {
            expressions,
            equations,
            boundary_conditions,
        }
    }

    pub fn get_expressions(&self) -> Vec<&dyn Expression> {
        self.expressions.iter().map(|e| e.as_ref()).collect()
    }

    pub fn get_equations(&self) -> Vec<&dyn EquationDef> {
        self.equations.iter().map(|e| e.as_ref()).collect()
    }

    pub fn get_boundary_conditions(&self) -> &[Box<dyn BoundaryConditionDef>] {
        &self.boundary_conditions
    }
}