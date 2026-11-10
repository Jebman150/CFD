use rstest::rstest;
use gpu::*;

mod test_kernel;

const ARRAY_LENGTH: usize = 2_usize.pow(21);

#[rstest]
fn benchmark_reduction_execution() -> anyhow::Result<()> {
    let mut gpu = GPU::new()?;

    let a = gpu.create_array_mut(ARRAY_LENGTH, 10.0f32);
    let b = gpu.create_array_mut(ARRAY_LENGTH, 10.0f32);

    let n = gpu.create_global_mut_scalar(ARRAY_LENGTH as u32);
    let output = gpu.create_global_mut_scalar(0.0f32);

    let partial = gpu.compile_kernel(test_kernel::reduce_partial());
    let finish = gpu.compile_kernel(test_kernel::reduce_finish());

    let reduction_plan = gpu.record_execution(|recorder| {
        let mut n_value = ARRAY_LENGTH;
        let mut forward = true;

        while n_value > 64 {
            recorder.execute(
                partial,
                test_kernel::partial_args(forward, &a, &b, n_value as u32),
                (n_value as u32, 1, 1),
            );

            n_value = (n_value + 63) / 64;
            forward = !forward;
        }

        recorder.execute(
            finish,
            test_kernel::finish_args(forward, &a, &b, n_value as u32, &output),
            (n_value as u32, 1, 1),
        );
    });

    // Warm-up
    measure_execution(
        &mut gpu,
        &reduction_plan,
        &n
    );
    
    // Actual measurement
    let mut measures = Vec::new();
    for _ in 0..10 {
        measures.push(
            measure_execution(
                &mut gpu,
                &reduction_plan,
                &n
            )
        );
    }

    let mean = measures.iter().sum::<usize>() / measures.len();
    println!("RESULTS:");
    println!(" - Mean: {}", mean);
    println!(" - Min: {}", measures.iter().min().unwrap());
    println!(" - Max: {}", measures.iter().max().unwrap());
    println!(" - Deviation: {}", (measures.iter().map(|v| (*v as f32 - mean as f32).powf(2.0)).sum::<f32>() / measures.len() as f32).sqrt());
    println!(" - Timeline: {:?}", measures);

    Ok(())
}

fn measure_execution(
    gpu: &mut GPU,
    plan: &ExecutionPlan,
    n: &GPUScalar<u32>,
) -> usize {
    let now = std::time::Instant::now();
    let mut i = 0;
    while now.elapsed().as_secs_f64() < 1.0 {
        gpu.execute_plan(plan).unwrap();

        i += 1;
    }
    i
}