

pub fn assert_fields_close<T: std::fmt::Debug>(
    actual: &[T],
    expected: &[T],
    tolerance: f32,
    distance: impl Fn(&T, &T) -> f32,
) -> anyhow::Result<()> {
    anyhow::ensure!(
        actual.len() == expected.len(),
        "Field sizes differ: {} != {}",
        actual.len(),
        expected.len()
    );

    for (i, (result, exact)) in actual.iter().zip(expected).enumerate() {
        let error = distance(result, exact);

        anyhow::ensure!(
            error < tolerance,
            "Unexpected value {:?} at index {}: expected {:?}, distance {}",
            result,
            i,
            exact,
            error
        );
    }

    Ok(())
}

pub fn assert_field_close_val<T: std::fmt::Debug>(
    actual: &[T],
    expected: &T,
    tolerance: f32,
    distance: impl Fn(&T, &T) -> f32,
) -> anyhow::Result<()> {
    for (i, result) in actual.iter().enumerate() {
        let error = distance(result, expected);

        anyhow::ensure!(
            error < tolerance,
            "Unexpected value {:?} at index {}: expected {:?}, distance {}",
            result,
            i,
            expected,
            error
        );
    }

    Ok(())
}