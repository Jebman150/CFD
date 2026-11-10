use std::fs::OpenOptions;

use rand::{RngExt, SeedableRng};
use tracing_subscriber::{Layer, layer::SubscriberExt};



pub fn with_test_tracing<T>(
    log_name: &str,
    test: impl FnOnce() -> T,
) -> T {
    std::fs::create_dir_all("tests/log").unwrap();

    let file = OpenOptions::new()
        .create(true)
        .write(true)
        .open(format!("tests/log/{log_name}.log"))
        .unwrap();

    let subscriber = tracing_subscriber::registry()
        .with(
            tracing_subscriber::fmt::layer()
                .with_ansi(false)
                .with_writer(file),
        )
        .with(
            tracing_subscriber::fmt::layer()
                .with_filter(tracing_subscriber::filter::LevelFilter::INFO),
        );

    tracing::subscriber::with_default(subscriber, test)
}

pub fn generate_random_vector(
    count: usize,
    seed: u64,
) -> Vec<f32> {
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);

    let f = (0..count)
        .map(|_| rng.random_range(-10.0..10.0))
        .collect();

    f
}

pub fn generate_random(
    seed: u64,
) -> f32 {
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);

    rng.random_range(-10.0..10.0)
}