use std::sync::Arc;

use crate::{GPUContext, ParameterLayout, gpu::{init_helper, kernel::LeafKernel, kernel_resources::ParameterResource}};



pub mod gauss_seidel;
pub mod conjugate_gradient;

fn create_div_to_rhs_kernel(gpu_context: &Arc<GPUContext>, div: &wgpu::Buffer, output: &wgpu::Buffer, parameter_layout: &ParameterLayout) -> anyhow::Result<LeafKernel> {
    let mut layout_buffer_entries = Vec::new();
    init_helper::add_layout_buffer(&mut layout_buffer_entries, 0, true);
    init_helper::add_layout_buffer(&mut layout_buffer_entries, 1, false);
    init_helper::add_layout_buffer(&mut layout_buffer_entries, 2, true);
    init_helper::add_layout_buffer(&mut layout_buffer_entries, 3, true);

    let parameters = ParameterResource::new(gpu_context, parameter_layout.clone());

    Ok(LeafKernel::new("Divergence preparation")
        .build_pipeline(
            &gpu_context.device,
            "shaders/divergence_to_rhs.wgsl",
            "div_to_rhs",
            &layout_buffer_entries,
            &vec![
                (0, div),
                (1, output),
                (2, parameters.get_u32_buffer_ref()),
                (3, parameters.get_f32_buffer_ref())
            ],
            div.size() / std::mem::size_of::<f32>() as u64
        )?
        .add_parameter_resource(parameters)
    )
}