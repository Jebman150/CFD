use gpu::GPU;

use checks::TestCheck;


pub mod comparator;
pub mod checks;



pub struct TestChecks {
    checks: Vec<Box<dyn TestCheck>>,
}

impl TestChecks {
    pub fn new() -> Self {
        Self {
            checks: Vec::new(),
        }
    }

    pub fn add(
        &mut self,
        check: impl TestCheck + 'static,
    ) {
        self.checks.push(Box::new(check));
    }

    pub fn run(&self, gpu: &GPU) -> anyhow::Result<()> {
        for check in &self.checks {
            check.check(gpu)?;
        }

        Ok(())
    }
}