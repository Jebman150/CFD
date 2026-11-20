

pub mod datatypes;
pub mod expressions;
pub mod equations;
pub mod operators;
pub mod boundary_conditions;

#[cfg(test)]
mod test {
    use crate::maths::datatypes::field::VectorField;


    #[test]
    fn create_divergence_equation() {
        let v = VectorField::new("Velocity");
        let a = VectorField::new("Acceleration");

        let _time_der = v.ddt().equals(a.as_expr());
    }
}