use std::{marker::PhantomData, sync::Arc};

use crate::{Boundary, maths::{boundary_conditions::{BoundaryCondition, BoundaryValue, Condition}, datatypes::{FieldID, TensorType, typing::{Matrix, Scalar, Vector}}, equations::{Equation, EquationLhs, TimeDerivative}, expressions::{Expr, ExprKind, ExprNode, StorageType}, operators::OperatorNode}};

pub type ScalarField = Field<Scalar>;
pub type VectorField = Field<Vector>;
pub type MatrixField = Field<Matrix>;

pub struct Field<T>
where
    T: TensorType
{
    name: String,
    pub field_id: FieldID,
    pub self_access: Arc<ExprNode>,
    pub self_op_access: Arc<OperatorNode>,
    storage_type: StorageType,
    _marker: PhantomData<T>
}

impl<T: TensorType> Field<T> {
    pub fn new(name: &'static str) -> Self {
        let id = FieldID::new();

        Self {
            field_id: id,
            name: name.to_string(),
            self_access: Arc::new(ExprNode::new::<T>(ExprKind::Field(id, name.to_string()))),
            self_op_access: Arc::new(OperatorNode::Field(id)),
            storage_type: StorageType::Persistent { label: name.to_string() },
            _marker: PhantomData
        }
    }

    pub fn dirichlet(&self, boundary: Boundary, value: T::Datatype) -> BoundaryCondition<T> {
        BoundaryCondition::new(self.field_id, boundary, Condition::Dirichlet(BoundaryValue::Constant(value)))
    }

    pub fn neumann(&self, boundary: Boundary, value: T::Datatype) -> BoundaryCondition<T> {
        BoundaryCondition::new(self.field_id, boundary, Condition::Dirichlet(BoundaryValue::Constant(value)))
    }

    pub fn dirichlet_func(&self, boundary: Boundary, func: Arc<dyn Fn(f32, f32) -> T::Datatype + Send + Sync>) -> BoundaryCondition<T> {
        BoundaryCondition::new(self.field_id, boundary, Condition::Dirichlet(BoundaryValue::Function(func)))
    }

    pub fn equals(&self, rhs: &Expr<T>) -> Equation<T> {
        Equation::new(EquationLhs::Assignment { field_id: self.field_id }, rhs.get_inner().clone())
    }

    pub fn ddt(&self) -> TimeDerivative<T> {
        TimeDerivative::<T>::new(self.field_id)
    }

    pub fn as_expr(&self) -> Expr<T> {
        Expr::<T>::new(self.self_access.clone()).persist(&self.name)
    }
}