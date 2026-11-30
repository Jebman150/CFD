use crate::{Expr, spaces::Space};


pub struct Equation<S: Space, T, D> {
    pub lhs: Expr<S, T, D>,
    pub rhs: Expr<S, T, D>,
}

impl<S: Space, T, D> Equation<S, T, D> {
    pub fn new(lhs: Expr<S, T, D>, rhs: Expr<S, T, D>) -> Self {
        Self { lhs, rhs }
    }
}


impl<S: Space, T, D> std::fmt::Display for Equation<S, T, D> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "On {}: {} = {}", S::print(), self.lhs, self.rhs)
    }
}