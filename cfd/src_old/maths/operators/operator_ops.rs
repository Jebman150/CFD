use crate::maths::datatypes::TensorType;

use crate::maths::datatypes::typing::{
    HasAdd,
    HasSub
};
use crate::maths::operators::{Operator, OperatorNode};


impl<T, Rhs> std::ops::Add<Operator<Rhs>> for Operator<T>
where
    T: HasAdd<Rhs> + TensorType,
    T::Output: TensorType
{
    type Output = Operator<T::Output>;

    fn add(self, rhs: Operator<Rhs>) -> Self::Output {
        assert_eq!(self.field_id, rhs.field_id);
        Operator::<T::Output>::from_op(OperatorNode::Add(self.get_inner().clone(), rhs.get_inner().clone()), self.field_id)
    }
}

impl<T, Rhs> std::ops::Sub<Operator<Rhs>> for Operator<T>
where
    T: HasSub<Rhs> + TensorType,
    T::Output: TensorType
{
    type Output = Operator<T::Output>;

    fn sub(self, rhs: Operator<Rhs>) -> Self::Output {
        assert_eq!(self.field_id, rhs.field_id);
        Operator::<T::Output>::from_op(OperatorNode::Sub(self.get_inner().clone(), rhs.get_inner().clone()), self.field_id)
    }
}

impl<T> std::ops::Neg for Operator<T>
where
    T: TensorType
{
    type Output = Operator<T>;

    fn neg(self) -> Self::Output {
        Self::Output::from_op(OperatorNode::Neg(self.get_inner().clone()), self.field_id)
    }
}

impl<T> std::ops::Mul<Operator<T>> for f32
where
    T: TensorType
{
    type Output = Operator<T>;

    fn mul(self, rhs: Operator<T>) -> Self::Output {
        Self::Output::from_op(OperatorNode::Scale(rhs.get_inner().clone(), self), rhs.field_id)
    }
}