use std::{collections::HashMap, sync::Arc};

use wgpu::{BufferUsages, util::{BufferInitDescriptor, DeviceExt}};

use crate::{ComputeKernelID, GPUArray, GPUIndexable, GPUResource, KernelArguments, core::{compiler::layout_compiler::BindingSource, compute_shader_manager::{ComputeKernel, ComputeShaderManager}, execution_plan::plan::{DispatchSize, ExecutionPlan, KernelBindings, ParameterArena, PlannedDispatch, PlannedOperation}, kernel_preperation::argument_resolving::{ResolvedArguments, resolve_arguments, resolve_global_buffers}, wgpu_context::WGPUContext}, kernel_definition::ElementType, resources::GPUScalarBuffer};

enum OperationPlanner {
    DispatchPlanner(DispatchPlanner),
    GlobalBarrier,
    ReadBack(Box<dyn GPUResource>),
}

impl std::fmt::Debug for OperationPlanner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DispatchPlanner(d) => f.write_str(&format!("Dispatch of kernel {}", d.kernel.definition.name)),
            Self::GlobalBarrier => write!(f, "GlobalBarrier"),
            Self::ReadBack(_) => f.write_str(&format!("Readback of resource")),
        }
    }
}

pub struct ExecutionPlanner<'a> {
    wgpu_context: &'a WGPUContext,
    global_scalars: &'a HashMap<ElementType, GPUScalarBuffer>,
    kernel_manager: &'a ComputeShaderManager,
    planned: Vec<OperationPlanner>,
    parameter_arena: ParameterArenaBuilder,
}

impl<'a> ExecutionPlanner<'a> {
    pub fn new(
        wgpu_context: &'a WGPUContext,
        kernel_manager: &'a ComputeShaderManager,
        global_scalars: &'a HashMap<ElementType, GPUScalarBuffer>
    ) -> Self {
        Self {
            wgpu_context,
            global_scalars,
            kernel_manager,
            planned: Vec::new(),
            parameter_arena: ParameterArenaBuilder::new(),
        }
    }

    pub fn execute(
        &mut self,
        kernel_id: ComputeKernelID,
        kernel_args: KernelArguments,
        work_size: (u32, u32, u32)
    ) {
        let compute_kernel = self.kernel_manager.get_kernel(kernel_id);
        tracing::debug!("Preparing kernel {} for execution plan...", compute_kernel.definition.name);
        let mut resolved_arguments = resolve_arguments(&kernel_args, &compute_kernel);
        let resolved_global_buffers = resolve_global_buffers(self.global_scalars, &compute_kernel);

        resolved_arguments.resources.extend(resolved_global_buffers);

        let mut index_offset_uniforms: HashMap<ElementType, wgpu::Buffer> = HashMap::new();
        for param_pack in resolved_arguments.local_parameters.iter() {
            tracing::debug!("Uploading local parameter data: {:?}", bytemuck::cast_slice::<u8, u32>(&param_pack.data));
            let offset = self.parameter_arena.reserve_space(param_pack.element_type, &param_pack.data);
            tracing::debug!("Uploading local index offset of {} for type {}", offset, param_pack.element_type.to_wgsl());
            index_offset_uniforms.insert(
                param_pack.element_type,
                create_uniform(self.wgpu_context, offset)
            );
        }

        let group_size = compute_kernel.definition.workgroup_size;
        tracing::debug!("Planning dispatch of {:?} groups", group_size);

        self.planned.push(OperationPlanner::DispatchPlanner(DispatchPlanner {
            kernel: compute_kernel,
            resolved_arguments,
            index_offset_uniforms: index_offset_uniforms,
            dispatch_size: DispatchSize(
                work_size.0.div_ceil(group_size.0),
                work_size.1.div_ceil(group_size.1),
                work_size.2.div_ceil(group_size.2)
            ),
        }));
    }

    pub fn global_barrier(&mut self) {
        self.planned.push(OperationPlanner::GlobalBarrier);
    }

    pub fn print_read_back(&mut self, res: Box<dyn GPUResource>) {
        self.planned.push(OperationPlanner::ReadBack(res));
    }

    pub fn finish(self) -> ExecutionPlan {
        tracing::debug!("Finished recording of execution plan:");
        for (index, planned) in self.planned.iter().enumerate() {
            tracing::debug!(" {}. Planned operation {:?}", index, planned);
        }
        let parameter_arena = self.parameter_arena.finish(self.wgpu_context);

        let operations = self.planned.into_iter()
            .map(|planned_operation| {
                match planned_operation {
                    OperationPlanner::DispatchPlanner(d) => d.finish(self.wgpu_context, &parameter_arena),
                    OperationPlanner::GlobalBarrier => PlannedOperation::GlobalBarrier,
                    OperationPlanner::ReadBack(a) => PlannedOperation::ReadBack(a)
                }
            }).collect();

        ExecutionPlan::new(
            operations,
            parameter_arena,
        )
    }
}

struct DispatchPlanner {
    kernel: Arc<ComputeKernel>,
    resolved_arguments: ResolvedArguments,
    index_offset_uniforms: HashMap<ElementType, wgpu::Buffer>,
    dispatch_size: DispatchSize,
}

impl DispatchPlanner {
    pub fn finish(self, wgpu_context: &WGPUContext, parameter_arena: &ParameterArena) -> PlannedOperation {
        tracing::debug!("Finishing kernel {},", self.kernel.definition.name);
        let mut bind_groups = vec![Vec::new(); 3];
        for arg in self.resolved_arguments.resources.iter() {
            tracing::debug!("Resolved resource for group {} binding {},", arg.group, arg.binding);
            let group = arg.group;
            if group >= bind_groups.len() as u32 {
                bind_groups.push(Vec::new());
            }
            let Some(bind_group) = bind_groups.get_mut(group as usize) else {
                panic!("No bind group entry vector created for index {}.", group);
            };

            bind_group.push(wgpu::BindGroupEntry{
                binding: arg.binding,
                resource: arg.buffer.as_entire_binding(),
            });
        }

        let global_index_buffer = 
        if self.resolved_arguments.global_indices.data.len() != 0 {
            tracing::debug!("Created global index buffer.");
            Some(wgpu_context.device.create_buffer_init(&BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(&self.resolved_arguments.global_indices.data),
                usage: BufferUsages::STORAGE
            }))
        } else {
            None
        };

        let mut parameter_bind_group = Vec::new();
        for binding in self.kernel.kernel_layout.bind_groups[1].bindings.iter() {
            match &binding.source {
                BindingSource::LocalParameterBuffer { parameter_type, parameters: _, size: _ } => {
                    tracing::debug!("Added binding {} for parameter buffer of type {}", binding.index, parameter_type.to_wgsl());
                    parameter_bind_group.push(wgpu::BindGroupEntry{
                        binding: binding.index,
                        resource: parameter_arena.get_buffer_ref(parameter_type).as_entire_binding(),
                    });
                },
                BindingSource::LocalParameterIndexUniform { element_type } => {
                    tracing::debug!("Added binding {} for parameter indices of type {}", binding.index, element_type.to_wgsl());
                    parameter_bind_group.push(wgpu::BindGroupEntry{
                        binding: binding.index,
                        resource: self.index_offset_uniforms.get(element_type).unwrap().as_entire_binding(),
                    });
                },
                BindingSource::GlobalParameterIndexBuffer { parameters: _ } => {
                    let Some(buf) = &global_index_buffer else {
                        panic!("Missing global index buffer for kernel {}!", self.kernel.definition.name);
                    };
                    tracing::debug!("Added binding {} for global indices", binding.index);
                    parameter_bind_group.push(wgpu::BindGroupEntry{
                        binding: binding.index,
                        resource: buf.as_entire_binding(),
                    });
                },
                _ => {},
            }
        }

        bind_groups[1] = parameter_bind_group;

        let bind_groups = bind_groups.iter()
            .enumerate()
            .map(|(index, g)| {
                wgpu_context.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(&format!("Group {}", index)),
                    layout: &self.kernel.bind_group_layouts[index],
                    entries: g
                })
            })
            .collect();

        PlannedOperation::Dispatch(
            PlannedDispatch {
                kernel: self.kernel,
                bindings: KernelBindings { bind_groups },
                size: self.dispatch_size,
                local_parameter_index_offset: self.index_offset_uniforms,
                global_index_buffer,
            }
        )
    }
}

struct ParameterArenaBuilder {
    staging: HashMap<ElementType, Vec<u8>>,
}

impl ParameterArenaBuilder {
    pub fn new() -> Self {
        Self {
            staging: HashMap::new()
        }
    }

    pub fn reserve_space(&mut self, element_type: ElementType, data: &[u8]) -> u32 {
        let entry = self.staging.entry(element_type).or_insert(Vec::new());
        let idx = entry.len() as u32 / std::mem::size_of::<u32>() as u32;
        entry.extend_from_slice(data);
        idx
    }

    pub fn finish(self, wgpu_context: &WGPUContext) -> ParameterArena {
        let buffer_map = self.staging.into_iter()
            .map(|(element, data)| {
                tracing::debug!("Created parameter arena for type {} with size {} bytes, initialized with {:?}.", element.to_wgsl(), data.len(), data);
                (
                    element,
                    wgpu_context.device.create_buffer_init(&BufferInitDescriptor {
                        label: None,
                        contents: bytemuck::cast_slice(&data),
                        usage: BufferUsages::STORAGE
                    })
                )
            }).collect();
        
        ParameterArena::new(buffer_map)
    }
}

fn create_uniform(wgpu_context: &WGPUContext, value: u32) -> wgpu::Buffer {
    wgpu_context.device.create_buffer_init(&BufferInitDescriptor {
        label: None,
        contents: bytemuck::bytes_of(&value),
        usage: BufferUsages::UNIFORM,
    })
}