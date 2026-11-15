use crate::maths::{equations::EquationDef, expressions::Expression};

#[macro_export]
macro_rules! definition {
    (
        expressions: [$($expr:expr),* $(,)?],
        equations: [$($equ:expr),* $(,)?] $(,)?
    ) => {
        SimulationDefinition::new(
            vec![$(Box::new($expr)),*],
            vec![$(Box::new($equ)),*],
        )
    };
}

pub struct SimulationDefinition {
    expressions: Vec<Box<dyn Expression>>,
    equations: Vec<Box<dyn EquationDef>>,
}

impl SimulationDefinition {
    pub fn new(expressions: Vec<Box<dyn Expression>>, equations: Vec<Box<dyn EquationDef>>) -> Self {
        Self {
            expressions: expressions,
            equations: equations,
        }
    }

    pub fn get_expressions(&self) -> Vec<&dyn Expression> {
        self.expressions.iter().map(|e| e.as_ref()).collect()
    }

    pub fn get_equations(&self) -> Vec<&dyn EquationDef> {
        self.equations.iter().map(|e| e.as_ref()).collect()
    }
}