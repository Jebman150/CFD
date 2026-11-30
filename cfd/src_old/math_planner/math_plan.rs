use std::{collections::HashMap, sync::Arc};

use crate::{discretization::discrete_plan::Axis, execution_plan::*, maths::{datatypes::ValueType, operators::OperatorNode}};

pub type MathPlan = ExecutionPlan<MathOp, MathTy>;

#[derive(Debug, Clone, PartialEq)]
pub enum MathOp {
    Divergence,
    Laplacian,
    Gradient,

    SolvePDE(Arc<OperatorNode>),
    TimeIntegrator,
    Assign,

    Add,
    Sub,
    Mul,

    Scale(f32),
    Neg
}

#[derive(Debug, Clone, PartialEq)]
pub enum MathTy {
    Scalar,
    Vector,
    Matrix,
}

impl Into<MathTy> for ValueType {
    fn into(self) -> MathTy {
        match self {
            ValueType::Scalar => MathTy::Scalar,
            ValueType::Vector => MathTy::Vector,
            ValueType::Matrix => MathTy::Matrix,
        }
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

impl MathOp {
    pub fn get_derivative_scheme(&self) -> HashMap<ValueType, Vec<DerivativeComponent>> {
        match self {
            MathOp::Gradient => HashMap::from_iter([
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
            MathOp::Divergence => HashMap::from_iter([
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

