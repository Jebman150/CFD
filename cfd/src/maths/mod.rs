

pub mod datatypes;
pub mod expressions;
pub mod equations;

#[cfg(test)]
mod test {
    use crate::maths::datatypes::vector_field::VectorField;

    #[test]
    fn create_divergence_equation() {
        let v = VectorField::new("Velocity");
        let a = VectorField::new("Acceleration");

        let time_der = v.ddt().equals(&a);
    }
}