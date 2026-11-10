use std::sync::Arc;

use anyhow::Error;

use crate::{GPUContext, ParameterLayout, SIUnitDimensions, ScalarFieldID, SimulationState, engine::operations::{KernelOperation, parameter_validation::{ParameterRequirement, ParameterRequirementLayout}}, gpu::{init_helper, kernel::{ComputeKernel, LeafKernel, MultiStageKernel}, kernel_resources::{ParameterResource, StorageBuffer}}};



pub struct GaussSeidelSolver {
    pub divergence: ScalarFieldID,
    pub pressure: ScalarFieldID,
    pub parameter_layout: ParameterLayout,
}

impl KernelOperation for GaussSeidelSolver {
    fn name(&self) -> &'static str {
        "Red Black Gauss Seidel Pressure Solver"
    }

    fn validate(&self, state: &SimulationState) -> anyhow::Result<()> {
        let divergence_meta = state.get_scalar_field_metadata(self.divergence)?;
        let pressure_meta = state.get_scalar_field_metadata(self.pressure)?;

        if divergence_meta.si_unit != SIUnitDimensions::div(&SIUnitDimensions::VELOCITY) {
            return Err(Error::msg(format!("Validation error: expected divergence field for pressure solver, got {}", divergence_meta.si_unit)));
        }
        if pressure_meta.si_unit != SIUnitDimensions::PRESSURE {
            return Err(Error::msg(format!("Validation error: expected pressure field for pressure solver, got {}", pressure_meta.si_unit)));
        }

        let parameter_requirements = ParameterRequirementLayout {
            u32_requirements: vec![
                ParameterRequirement {
                    name: "Grid size x",
                    units: SIUnitDimensions::NO_UNIT
                },
                ParameterRequirement {
                    name: "Grid size y",
                    units: SIUnitDimensions::NO_UNIT
                },
            ],
            f32_requirements: vec![
                ParameterRequirement {
                    name: "Grid dx",
                    units: SIUnitDimensions::LENGTH
                },
                ParameterRequirement {
                    name: "Grid dy",
                    units: SIUnitDimensions::LENGTH
                },
                ParameterRequirement {
                    name: "Delta t",
                    units: SIUnitDimensions::TIME
                },
                ParameterRequirement {
                    name: "Density",
                    units: SIUnitDimensions::DENSITY
                },
            ],
        };

        parameter_requirements.validate(state.parameter_ref(), &self.parameter_layout)?;

        Ok(())
    }
    
    fn create_kernel(&self, gpu_context: &Arc<GPUContext>, state: &SimulationState) -> anyhow::Result<Box<dyn ComputeKernel>> {
        let pressure_field = state.get_scalar_field(self.pressure)?;
        let divergence_field = state.get_scalar_field(self.divergence)?;

        let rhs_field = StorageBuffer::new(gpu_context, divergence_field.get_buffer_ref().size());

        let f32_params = self.parameter_layout.get_f32_params();
        let u32_params = self.parameter_layout.get_u32_params();
        let preprocessor_parameter_layout = ParameterLayout::new(
            vec![f32_params[2], f32_params[3]],
            u32_params.to_vec()
        );

        let preprocessing_kernel = super::create_div_to_rhs_kernel(
            gpu_context,
            divergence_field.get_buffer_ref(), 
            rhs_field.get_buffer_ref(),
            &preprocessor_parameter_layout
        )?;

        let mut layout_buffer_entries = Vec::new();
        init_helper::add_layout_buffer(&mut layout_buffer_entries, 0, true);
        init_helper::add_layout_buffer(&mut layout_buffer_entries, 1, false);
        init_helper::add_layout_buffer(&mut layout_buffer_entries, 2, true);
        init_helper::add_layout_buffer(&mut layout_buffer_entries, 3, true);

        let parameters = ParameterResource::new(gpu_context, self.parameter_layout.clone());

        let red_update = LeafKernel::new("Gauss seidel red update")
            .build_pipeline(
                &gpu_context.device,
                "shaders/rbgs.wgsl",
                "red_gs_iteration",
                &layout_buffer_entries,
                &vec![
                    (0, rhs_field.get_buffer_ref()),
                    (1, pressure_field.get_buffer_ref()),
                    (2, &parameters.get_u32_buffer_ref()),
                    (3, &parameters.get_f32_buffer_ref())
                ],
                divergence_field.get_buffer_ref().size() / std::mem::size_of::<f32>() as u64
            )?
            .add_parameter_resource(parameters.clone());

        let black_update = LeafKernel::new("Gauss seidel black update")
            .build_pipeline(
                &gpu_context.device,
                "shaders/rbgs.wgsl",
                "black_gs_iteration",
                &layout_buffer_entries,
                &vec![
                    (0, rhs_field.get_buffer_ref()),
                    (1, pressure_field.get_buffer_ref()),
                    (2, &parameters.get_u32_buffer_ref()),
                    (3, &parameters.get_f32_buffer_ref())
                ],
                divergence_field.get_buffer_ref().size() / std::mem::size_of::<f32>() as u64
            )?
            .add_parameter_resource(parameters);

        Ok(Box::new(MultiStageKernel::new(
                "Gauss Seidel KernelID", 
                vec![red_update, black_update], 
                100
            )
            .add_preprocessor(vec![preprocessing_kernel])
            .add_storage_buffer(rhs_field)
        ))
    }
    
    fn get_param_layout(&self) -> &ParameterLayout {
        &self.parameter_layout
    }    
}