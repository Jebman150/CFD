use std::{collections::HashMap, fmt::Debug, ops::Index, sync::Arc};

use dyn_clone::DynClone;

use crate::maths::datatypes::{FieldID, TensorType};



pub trait BoundaryConditionDef: Debug + DynClone {
    fn get_id(&self) -> FieldID;
    fn get_ghost_value(
        &self,
        interior_value: f32,
        x: f32,
        y: f32,
        h: f32,
        component: usize,
        boundary: Boundary,
    ) -> f32;
}

dyn_clone::clone_trait_object!(BoundaryConditionDef);

#[derive(Debug, Clone)]
pub struct BoundaryCondition<T>
where 
    T: TensorType
{
    field_id: FieldID,
    conditions: HashMap<Boundary, Condition<T>>,
}

impl<T> BoundaryCondition<T>
where 
    T: TensorType
{
    pub fn new(id: FieldID, boundary: Boundary, condition: Condition<T>) -> Self {
        Self {
            field_id: id,
            conditions: HashMap::from_iter([(boundary, condition)])
        }
    }

    pub fn dirichlet(mut self, boundary: Boundary, value: T::Datatype) -> Self {
        self.conditions.insert(boundary, Condition::Dirichlet(BoundaryValue::Constant(value)));
        self
    }

    pub fn dirichlet_func(mut self, boundary: Boundary, func: Arc<dyn Fn(f32, f32) -> T::Datatype + Send + Sync>) -> Self {
        self.conditions.insert(boundary, Condition::Dirichlet(BoundaryValue::Function(func)));
        self
    }

    pub fn neumann(mut self, boundary: Boundary, value: T::Datatype) -> Self {
        self.conditions.insert(boundary, Condition::Neumann(BoundaryValue::Constant(value)));
        self
    }

    pub fn periodic(mut self, boundary: Boundary) -> Self {
        self.conditions.insert(boundary, Condition::Periodic);
        self
    }
}

impl<T> BoundaryConditionDef for BoundaryCondition<T>
where 
    T: TensorType,
    T::Datatype: Index<usize, Output = f32>,
{
    fn get_id(&self) -> FieldID {
        self.field_id
    }
    
    fn get_ghost_value(
        &self,
        interior_value: f32,
        x: f32,
        y: f32,
        h: f32,
        component: usize,
        boundary: Boundary,
    ) -> f32 {
        let cond = self.conditions.get(&boundary).unwrap_or_else( ||
            match self.conditions.get(&Boundary::All) {
                Some(bc) => bc,
                None => {
                    tracing::error!("Could not find boundary condition for boundary {:?}", boundary);
                    tracing::error!("Available boundary conditions: {:?}", self.conditions.keys().collect::<Vec<&Boundary>>());
                    panic!("Invalid boundary conditions!");
                }
            }
        );
        match cond {
            Condition::Dirichlet(value) => {
                let boundary_value = value.evaluate(x, y);

                2.0 * boundary_value[component] - interior_value
            }

            Condition::Neumann(value) => {
                let derivative = value.evaluate(x, y);

                interior_value + h * derivative[component]
            }

            Condition::Periodic => {
                unimplemented!("Periodic boundary conditions are not implemented yet")
            }
        }
    }
}

#[derive(Debug, Clone)]
pub enum Condition<T>
where
    T: TensorType
{
    Dirichlet(BoundaryValue<T::Datatype>),
    Neumann(BoundaryValue<T::Datatype>),
    Periodic,
}

#[derive(Debug, PartialEq, Eq, Clone, Copy, Hash)]
pub enum Boundary {
    Left,
    Right,
    Top,
    Bottom,
    All,
}

#[derive(Clone)]
pub enum BoundaryValue<T> {
    Constant(T),
    Function(
        Arc<dyn Fn(f32, f32) -> T + Send + Sync>,
    )
}

impl<T: Copy> BoundaryValue<T> {
    pub fn evaluate(&self, x: f32, y: f32) -> T {
        match self {
            BoundaryValue::Constant(c) => *c,
            BoundaryValue::Function(func) => func(x, y),
        }
    }
}

impl<T: Debug> std::fmt::Debug for BoundaryValue<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Constant(arg0) => f.debug_tuple("Constant").field(arg0).finish(),
            Self::Function(..) => f.debug_tuple("Function").finish(),
        }
    }
}