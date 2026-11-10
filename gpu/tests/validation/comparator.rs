

pub trait Comparator<T> {
    fn compare(
        &self,
        expected: &[T],
        actual: &[T],
    ) -> anyhow::Result<()>;
}

pub struct ExactComparator;

impl<T> Comparator<T> for ExactComparator
where
    T: PartialEq + std::fmt::Debug
{
    fn compare(
        &self,
        expected: &[T],
        actual: &[T],
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            expected.len() == actual.len(),
            "Expected len ({}) did not match the actual len ({})!",
            expected.len(),
            actual.len()
        );

        for (i, (e, a)) in expected.iter().zip(actual.iter()).enumerate() {
            anyhow::ensure!(
                e == a,
                "Mismatch at index {i}: Expected {e:?} but got {a:?}!"
            );
        }
        Ok(())
    }
}

pub struct ApproximateComparator<T> {
    pub epsilon: T,
    pub rel_epsilon: T,
}

impl<T> Comparator<T> for ApproximateComparator<T>
where
    T: PartialEq + std::fmt::Debug + num_traits::Float,
{
    fn compare(
        &self,
        expected: &[T],
        actual: &[T],
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            expected.len() == actual.len(),
            "Expected len ({}) did not match the actual len ({})!",
            expected.len(),
            actual.len()
        );


        for (i, (e, a)) in expected.iter().zip(actual.iter()).enumerate() {
            let err = (*e - *a).abs();
            let threshold = (self.epsilon) + (e.abs() * self.rel_epsilon);
            anyhow::ensure!(
                err.abs() <= threshold,
                "Mismatch at index {i}: Error {err:?} was larger than threshold ({threshold:?})!"
            );
        }
        Ok(())
    }
}