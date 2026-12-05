use crate::*;

pub mod compiled_simulation;


pub trait SimulationWorkflow<B: Backend, const D: usize> {
    type State;

    fn initialize(
        &self,
        simulation: &mut Simulation<B>,
        mesh: &Mesh<D>,
    ) -> anyhow::Result<Self::State>;

    fn prepare(
        &self,
        simulation: &mut Simulation<B>,
        mesh: &Mesh<D>,
        state: &mut Self::State,
    ) -> anyhow::Result<()> {
        Ok(())
    }

    fn advance(
        &self,
        simulation: &mut Simulation<B>,
        mesh: &Mesh<D>,
        state: &mut Self::State,
        step: StepInfo,
    ) -> anyhow::Result<()>;
}

#[derive(Clone, Copy)]
pub struct StepInfo {
    pub index: u64,
    pub time: f64,
    pub dt: f32,
}