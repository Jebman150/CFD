use crate::{Backend, Mesh, Simulation, workflow::{SimulationWorkflow, StepInfo}};



pub struct CompiledSimulation<
    B: Backend,
    W: SimulationWorkflow<B, D>,
    const D: usize,
> {
    simulation: Simulation<B>,
    mesh: Mesh<D>,
    workflow: W,
    state: W::State,

    dt: f32,
    time: f64,
    step: u64,
}

impl<
    B: Backend,
    W: SimulationWorkflow<B, D>,
    const D: usize,
> CompiledSimulation<B, W, D> {

    pub fn compile(
        mut simulation: Simulation<B>,
        mesh: Mesh<D>,
        workflow: W,
        dt: f32,
    ) -> anyhow::Result<CompiledSimulation<B, W, D>>
    where
        W: SimulationWorkflow<B, D>,
    {
        anyhow::ensure!(
            dt.is_finite() && dt > 0.0,
            "Time step must be positive and finite"
        );

        let mut state = workflow.initialize(
            &mut simulation,
            &mesh,
        )?;

        workflow.prepare(
            &mut simulation,
            &mesh,
            &mut state,
        )?;

        Ok(CompiledSimulation {
            simulation,
            mesh,
            workflow,
            state,
            dt,
            time: 0.0,
            step: 0,
        })
    }

    pub fn advance(&mut self) -> anyhow::Result<()> {
        let info = StepInfo {
            index: self.step,
            time: self.time,
            dt: self.dt,
        };

        self.workflow.advance(
            &mut self.simulation,
            &self.mesh,
            &mut self.state,
            info,
        )?;

        self.step += 1;
        self.time += self.dt as f64;

        Ok(())
    }

    pub fn advance_n(&mut self, count: usize) -> anyhow::Result<()> {
        for _ in 0..count {
            self.advance()?;
        }

        Ok(())
    }

    pub fn state(&self) -> &W::State {
        &self.state
    }

    pub fn state_mut(&mut self) -> &mut W::State {
        &mut self.state
    }

    pub fn time(&self) -> f64 {
        self.time
    }

    pub fn step(&self) -> u64 {
        self.step
    }

    pub fn mesh(&self) -> &Mesh<D> {
        &self.mesh
    }
}