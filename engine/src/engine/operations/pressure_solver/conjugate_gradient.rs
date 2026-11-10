use std::sync::Arc;

use anyhow::Error;

use crate::{GPUContext, ParameterLayout, SIUnitDimensions, ScalarFieldID, SimulationState, engine::operations::{KernelOperation, parameter_validation::{ParameterRequirement, ParameterRequirementLayout}}, gpu::{init_helper, kernel::{ComputeKernel, LeafKernel, MultiStageKernel}, kernel_resources::{BufferCopy, LocalParameters, ParameterResource, StorageBuffer}}};



pub struct ConjugateGradientSolver {
    pub divergence: ScalarFieldID,
    pub pressure: ScalarFieldID,
    pub is_solid: ScalarFieldID,
    pub parameter_layout: ParameterLayout,
}

impl KernelOperation for ConjugateGradientSolver {
    fn name(&self) -> &'static str {
        "Conjugate Gradient Pressure Solver"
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
        let is_solid_field = state.get_scalar_field(self.is_solid)?;

        let capacity = divergence_field.get_buffer_ref().size();

        let rhs_field = StorageBuffer::new(gpu_context, capacity);

        let ap = StorageBuffer::new(gpu_context, capacity);
        let partial1 = StorageBuffer::new(gpu_context, capacity);
        let partial2 = StorageBuffer::new(gpu_context, capacity);
        let p = BufferCopy::new(gpu_context, rhs_field.get_buffer_ref());
        let r = BufferCopy::new(gpu_context, rhs_field.get_buffer_ref());

        let parameters = ParameterResource::new(gpu_context, self.parameter_layout.clone());

        let local_variables = LocalParameters::new(gpu_context, 1, 1);

        let f32_params = self.parameter_layout.get_f32_params();
        let u32_params = self.parameter_layout.get_u32_params();
        let preprocessor_parameter_layout = ParameterLayout::new(
            vec![f32_params[2], f32_params[3]],
            u32_params.to_vec()
        );

        let reduction_1_to_2_kernel = construct_reduction_kernel(
            &gpu_context.device,
            partial1.get_buffer_ref(),
            partial2.get_buffer_ref(),
            local_variables.get_u32_buffer_ref()
        )?;
        let reduction_2_to_1_kernel = construct_reduction_kernel(
            &gpu_context.device,
            partial2.get_buffer_ref(),
            partial1.get_buffer_ref(),
            local_variables.get_u32_buffer_ref()
        )?;

        let reduction_nupdate_kernel = construct_reduction_nupdate(
            &gpu_context.device, 
            local_variables.get_u32_buffer_ref()
        )?;

        let reduction_iterations = (pressure_field.metadata().layout.total_count() as f32).log(64.0).ceil() as usize;
        let reduction_output = if reduction_iterations % 2 == 0 {
            &partial1
        } else {
            &partial2
        };

        let div_to_rhs_kernel = super::create_div_to_rhs_kernel(
            gpu_context,
            divergence_field.get_buffer_ref(), 
            rhs_field.get_buffer_ref(),
            &preprocessor_parameter_layout
        )?;

        let mul_r_r_kernel = create_mul_kernel(
            &gpu_context.device,
            r.get_buffer_ref(),
            local_variables.get_u32_buffer_ref(),
            partial1.get_buffer_ref(),
        )?;

        let pressure_apply_kernel = construct_apply_kernel(
            &gpu_context.device, 
            parameters.get_u32_buffer_ref(),
            parameters.get_f32_buffer_ref(),
            local_variables.get_u32_buffer_ref(),
            pressure_field.get_buffer_ref(),
            ap.get_buffer_ref(),
            is_solid_field.get_buffer_ref(),
            partial1.get_buffer_ref(),
        )?;

        let residual_init_kernel = create_rp_init_kernel(
            &gpu_context.device, 
            rhs_field.get_buffer_ref(),
            ap.get_buffer_ref(),
            r.get_buffer_ref(),
            p.get_buffer_ref()
        )?;

        let rs_update_kernel = construct_update_rs_kernel(
            &gpu_context.device, 
            reduction_output.get_buffer_ref(), 
            local_variables.get_f32_buffer_ref(),
        )?;

        let mut preprocessor = vec![
            div_to_rhs_kernel,
            pressure_apply_kernel,
            residual_init_kernel,
            mul_r_r_kernel
        ];
        let mut forward = true;
        for _ in 0..reduction_iterations {
            if forward {
                preprocessor.push(reduction_1_to_2_kernel.clone());
                forward = false;
            } else {
                preprocessor.push(reduction_2_to_1_kernel.clone());
                forward = true;
            }
            preprocessor.push(reduction_nupdate_kernel.clone());
        }
        preprocessor.push(rs_update_kernel.clone());

        let apply_kernel = construct_apply_kernel(
            &gpu_context.device, 
            parameters.get_u32_buffer_ref(),
            parameters.get_f32_buffer_ref(),
            local_variables.get_u32_buffer_ref(),
            p.get_buffer_ref(),
            ap.get_buffer_ref(),
            is_solid_field.get_buffer_ref(),
            partial1.get_buffer_ref(),
        )?;
        
        let update_xr_kernel = construct_update_xr_kernel(
            &gpu_context.device,
            pressure_field.get_buffer_ref(),
            ap.get_buffer_ref(),
            reduction_output.get_buffer_ref(),
            p.get_buffer_ref(),
            r.get_buffer_ref(),
            local_variables.get_u32_buffer_ref(),
            local_variables.get_f32_buffer_ref(),
            partial1.get_buffer_ref()
        )?;

        let update_p_kernel = construct_update_p_kernel(
            &gpu_context.device,
            reduction_output.get_buffer_ref(),
            p.get_buffer_ref(), 
            r.get_buffer_ref(),
            local_variables.get_f32_buffer_ref()
        )?;

        let mut stages = Vec::new();
        stages.push(apply_kernel);
        let mut forward = true;
        for _ in 0..reduction_iterations {
            if forward {
                stages.push(reduction_1_to_2_kernel.clone());
                forward = false;
            } else {
                stages.push(reduction_2_to_1_kernel.clone());
                forward = true;
            }
            stages.push(reduction_nupdate_kernel.clone());
        }
        stages.push(update_xr_kernel);
        forward = true;
        for _ in 0..reduction_iterations {
            if forward {
                stages.push(reduction_1_to_2_kernel.clone());
                forward = false;
            } else {
                stages.push(reduction_2_to_1_kernel.clone());
                forward = true;
            }
            stages.push(reduction_nupdate_kernel.clone());
        }
        stages.push(update_p_kernel);
        stages.push(rs_update_kernel);

        Ok(Box::new(MultiStageKernel::new(
                "Conjugate Gradient Kernel", 
                stages, 
                50
            )
            .add_buffer_copy(p)
            .add_buffer_copy(r)
            .add_parameter_resource(parameters)
            .add_local_parameters(local_variables)
            .add_storage_buffer(ap)
            .add_storage_buffer(partial1)
            .add_storage_buffer(partial2)
            .add_storage_buffer(rhs_field)
            .add_preprocessor(preprocessor)
        ))
    }
    
    fn get_param_layout(&self) -> &ParameterLayout {
        &self.parameter_layout
    }    
}

fn construct_apply_kernel(
    device: &std::sync::Arc<wgpu::Device>,
    u_params: &wgpu::Buffer,
    f_params: &wgpu::Buffer,
    local_uparams: &wgpu::Buffer,
    p: &wgpu::Buffer,
    ap: &wgpu::Buffer,
    is_solid: &wgpu::Buffer,
    reduction_input: &wgpu::Buffer,
) -> anyhow::Result<LeafKernel> {
    let mut layout_buffer_entries = Vec::new();
    init_helper::add_layout_buffer(&mut layout_buffer_entries, 1, true);
    init_helper::add_layout_buffer(&mut layout_buffer_entries, 2, true);
    init_helper::add_layout_buffer(&mut layout_buffer_entries, 4, true);
    init_helper::add_layout_buffer(&mut layout_buffer_entries, 5, false);
    init_helper::add_layout_buffer(&mut layout_buffer_entries, 8, false);
    init_helper::add_layout_buffer(&mut layout_buffer_entries, 10, false);
    init_helper::add_layout_buffer(&mut layout_buffer_entries, 11, false);

    LeafKernel::new("Laplacian apply")
        .build_pipeline(
            device,
            "shaders/cg.wgsl",
            "apply",
            &layout_buffer_entries,
            &vec![
                (1, u_params),
                (2, f_params),
                (4, is_solid),
                (5, ap),
                (8, local_uparams),
                (10, p),
                (11, reduction_input)
            ],
            p.size() / std::mem::size_of::<f32>() as u64,
        )
}

fn construct_reduction_kernel(
    device: &std::sync::Arc<wgpu::Device>,
    reduction_input: &wgpu::Buffer,
    reduction_output: &wgpu::Buffer,
    local_uparams: &wgpu::Buffer,
) -> anyhow::Result<LeafKernel> {
    let mut layout_buffer_entries = Vec::new();
    init_helper::add_layout_buffer(&mut layout_buffer_entries, 0, true);
    init_helper::add_layout_buffer(&mut layout_buffer_entries, 1, false);
    init_helper::add_layout_buffer(&mut layout_buffer_entries, 2, false);

    LeafKernel::new("Reduction kernel")
        .build_pipeline(
            device,
            "shaders/partial_reduction.wgsl",
            "main",
            &layout_buffer_entries,
            &vec![
                (0, reduction_input),
                (1, reduction_output),
                (2, local_uparams),
            ],
            reduction_input.size() / std::mem::size_of::<f32>() as u64,
        )
}

fn construct_reduction_nupdate(
    device: &std::sync::Arc<wgpu::Device>,
    local_uparams: &wgpu::Buffer,
) -> anyhow::Result<LeafKernel> {
    let mut layout_buffer_entries = Vec::new();
    init_helper::add_layout_buffer(&mut layout_buffer_entries, 2, false);

    LeafKernel::new("Reduction nupdate kernel")
        .build_pipeline(
            device,
            "shaders/partial_reduction.wgsl",
            "nupdate",
            &layout_buffer_entries,
            &vec![
                (2, local_uparams),
            ],
            1,
        )
}

fn construct_update_xr_kernel(
    device: &std::sync::Arc<wgpu::Device>,
    pressure: &wgpu::Buffer,
    ap_product: &wgpu::Buffer,
    reduction_output: &wgpu::Buffer,
    p: &wgpu::Buffer,
    r: &wgpu::Buffer,
    local_uparams: &wgpu::Buffer,
    local_fparams: &wgpu::Buffer,
    reduction_input: &wgpu::Buffer,
) -> anyhow::Result<LeafKernel> {
    let mut layout_buffer_entries = Vec::new();
    init_helper::add_layout_buffer(&mut layout_buffer_entries, 0, false);
    init_helper::add_layout_buffer(&mut layout_buffer_entries, 3, false);
    init_helper::add_layout_buffer(&mut layout_buffer_entries, 5, false);
    init_helper::add_layout_buffer(&mut layout_buffer_entries, 6, false);
    init_helper::add_layout_buffer(&mut layout_buffer_entries, 8, false);
    init_helper::add_layout_buffer(&mut layout_buffer_entries, 9, false);
    init_helper::add_layout_buffer(&mut layout_buffer_entries, 10, false);
    init_helper::add_layout_buffer(&mut layout_buffer_entries, 11, false);

    LeafKernel::new("Update xr kernel")
        .build_pipeline(
            device,
            "shaders/cg.wgsl",
            "update_xr",
            &layout_buffer_entries,
            &vec![
                (0, pressure),
                (3, local_fparams),
                (5, ap_product),
                (6, r),
                (8, local_uparams),
                (9, reduction_output),
                (10, p),
                (11, reduction_input)
            ],
            pressure.size() / std::mem::size_of::<f32>() as u64,
        )
}

fn construct_update_p_kernel(
    device: &std::sync::Arc<wgpu::Device>,
    reduction_output: &wgpu::Buffer,
    p: &wgpu::Buffer,
    r: &wgpu::Buffer,
    local_fparams: &wgpu::Buffer
) -> anyhow::Result<LeafKernel> {
    let mut layout_buffer_entries = Vec::new();
    init_helper::add_layout_buffer(&mut layout_buffer_entries, 3, false);
    init_helper::add_layout_buffer(&mut layout_buffer_entries, 6, false);
    init_helper::add_layout_buffer(&mut layout_buffer_entries, 7, true);
    init_helper::add_layout_buffer(&mut layout_buffer_entries, 10, false);

    LeafKernel::new("Update p kernel")
        .build_pipeline(
            device,
            "shaders/cg.wgsl",
            "update_p",
            &layout_buffer_entries,
            &vec![
                (3, local_fparams),
                (6, r),
                (7, reduction_output),
                (10, p)
            ],
            p.size() / std::mem::size_of::<f32>() as u64,
        )
}

fn create_mul_kernel(
    device: &std::sync::Arc<wgpu::Device>,
    r: &wgpu::Buffer,
    local_uparams: &wgpu::Buffer,
    reduction_input: &wgpu::Buffer,
) -> anyhow::Result<LeafKernel> {
    let mut layout_buffer_entries = Vec::new();
    init_helper::add_layout_buffer(&mut layout_buffer_entries, 6, false);
    init_helper::add_layout_buffer(&mut layout_buffer_entries, 8, false);
    init_helper::add_layout_buffer(&mut layout_buffer_entries, 11, false);

    LeafKernel::new("Mul r*r kernel")
        .build_pipeline(
            device,
            "shaders/cg.wgsl",
            "mul",
            &layout_buffer_entries,
            &vec![
                (6, r),
                (8, local_uparams),
                (11, reduction_input),
            ],
            r.size() / std::mem::size_of::<f32>() as u64,
        )
}

fn construct_update_rs_kernel(
    device: &std::sync::Arc<wgpu::Device>,
    reduction_output: &wgpu::Buffer,
    local_fparams: &wgpu::Buffer,
) -> anyhow::Result<LeafKernel> {
    let mut layout_buffer_entries = Vec::new();
    init_helper::add_layout_buffer(&mut layout_buffer_entries, 3, false);
    init_helper::add_layout_buffer(&mut layout_buffer_entries, 7, true);

    LeafKernel::new("RS update kernel")
        .build_pipeline(
            device,
            "shaders/cg.wgsl",
            "update_rs",
            &layout_buffer_entries,
            &vec![
                (3, local_fparams),
                (7, reduction_output),
            ],
            1,
        )
}

fn create_rp_init_kernel(
    device: &std::sync::Arc<wgpu::Device>,
    rhs: &wgpu::Buffer,
    ap: &wgpu::Buffer,
    r: &wgpu::Buffer,
    p: &wgpu::Buffer
) -> anyhow::Result<LeafKernel> {
    let mut layout_buffer_entries = Vec::new();
    init_helper::add_layout_buffer(&mut layout_buffer_entries, 5, false);
    init_helper::add_layout_buffer(&mut layout_buffer_entries, 6, false);
    init_helper::add_layout_buffer(&mut layout_buffer_entries, 10, false);
    init_helper::add_layout_buffer(&mut layout_buffer_entries, 12, true);

    LeafKernel::new("RP Initialization kernel")
        .build_pipeline(
            device,
            "shaders/cg.wgsl",
            "initialize_residual",
            &layout_buffer_entries,
            &vec![
                (5, ap),
                (6, r),
                (10, p),
                (12, rhs)
            ],
            r.size() / std::mem::size_of::<f32>() as u64,
        )
}