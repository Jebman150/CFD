use std::{any::TypeId, marker::PhantomData};

use wgpu::{BufferUsages, util::{BufferInitDescriptor, DeviceExt}};

use crate::kernel_definition::ResourceAccess;

pub trait GPUResource: std::fmt::Debug {
    fn buffer_ref(&self) -> &wgpu::Buffer;
    fn clone_box(&self) -> Box<dyn GPUResource>;
}

pub trait GPUIndexable: std::fmt::Debug {
    fn get_index(&self) -> u32;
    fn clone_box(&self) -> Box<dyn GPUIndexable>;
}

#[derive(Debug, Clone)]
pub struct GPUArray<T> {
    buffer: wgpu::Buffer,
    len: usize,
    gpu_access: ResourceAccess,
    _datatype: PhantomData<T>
}

impl<T> GPUArray<T>
where
    T: bytemuck::Pod
{
    pub fn from_slice(device: &wgpu::Device, data: &[T], usage: wgpu::BufferUsages) -> Self {
        let buffer = device.create_buffer_init(&BufferInitDescriptor {
            label: None,
            contents: bytemuck::cast_slice(data),
            usage,
        });

        Self {
            buffer,
            len: data.len(),
            gpu_access: ResourceAccess::ReadOnly,
            _datatype: PhantomData
        }
    }

    pub fn filled(device: &wgpu::Device, length: usize, value: T, usage: wgpu::BufferUsages) -> Self {
        let buffer = device.create_buffer_init(&BufferInitDescriptor {
            label: None,
            contents: &bytemuck::cast_slice(&vec![value; length]),
            usage,
        });

        Self {
            buffer,
            len: length,
            gpu_access: ResourceAccess::ReadOnly,
            _datatype: PhantomData
        }
    }

    pub fn mutable(mut self) -> Self {
        self.gpu_access = ResourceAccess::ReadWrite;
        self
    }

    pub fn element_type_id(&self) -> TypeId {
        TypeId::of::<T>()
    }

    pub fn size_bytes(&self) -> u64 {
        self.buffer.size()
    }

    pub fn size(&self) -> usize {
        self.len
    }

    pub fn buffer_ref(&self) -> &wgpu::Buffer {
        &self.buffer
    }
}


impl<T> GPUResource for GPUArray<T>
where
    T: Default + bytemuck::Pod + std::fmt::Debug
{
    fn buffer_ref(&self) -> &wgpu::Buffer {
        &self.buffer
    }
    
    fn clone_box(&self) -> Box<dyn GPUResource> {
        Box::new(self.clone())
    }
}

#[derive(Debug, Clone)]
pub struct GPUScalarBuffer {
    buffer: wgpu::Buffer,
    element_size: u64,
    capacity: u64,
    data: Vec<u8>,
    dirty_buffer: bool,
}

impl GPUScalarBuffer {
    pub fn new(wgpu_context: &crate::core::wgpu_context::WGPUContext, element_size: u64, initial_capacity: u64) -> Self {
        let buffer = wgpu_context.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: initial_capacity * element_size,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        Self {
            buffer,
            element_size,
            capacity: initial_capacity,
            data: Vec::new(),
            dirty_buffer: false
        }
    }

    pub fn update(&mut self, wgpu_context: &crate::core::wgpu_context::WGPUContext) {
        if self.dirty_buffer {
            self.buffer = wgpu_context.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: self.capacity * self.element_size,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            self.dirty_buffer = false;
        }
        wgpu_context.queue.write_buffer(
            &self.buffer,
            0,
            &self.data
        );
    }

    pub fn add(&mut self, bytes: &[u8]) {
        self.data.extend_from_slice(bytes);
        if self.len() >= self.capacity as usize {
            self.extend();
        }
    }

    pub fn write(&mut self, idx: usize, bytes: &[u8]) {
        for (storage, value) in self.data.iter_mut().skip(idx).zip(bytes.iter()) {
            *storage = *value;
        }
    }

    fn extend(&mut self) {
        self.capacity *= 2;
        self.dirty_buffer = true;
    }

    pub fn len(&self) -> usize {
        self.data.len() / self.element_size as usize
    }
}

impl GPUResource for GPUScalarBuffer {
    fn buffer_ref(&self) -> &wgpu::Buffer {
        &self.buffer
    }
    
    fn clone_box(&self) -> Box<dyn GPUResource> {
        Box::new(self.clone())
    }
}

#[derive(Debug, Clone)]
pub struct GPUScalar<T> {
    global_storage_index: u32,
    _datatype: PhantomData<T>
}

impl<T> GPUScalar<T> {
    pub fn new(index: u32) -> Self {
        Self {
            global_storage_index: index,
            _datatype: PhantomData
        }
    }
}

impl<T: std::fmt::Debug + Clone + 'static> GPUIndexable for GPUScalar<T> {
    fn get_index(&self) -> u32 {
        self.global_storage_index
    }
    
    fn clone_box(&self) -> Box<dyn GPUIndexable> {
        Box::new(self.clone())
    }
    
}

#[derive(Debug, Clone)]
pub enum ParamValue {
    U32(u32),
    I32(i32),
    F32(f32),
}

impl From<f32> for ParamValue {
    fn from(value: f32) -> Self {
        Self::F32(value)
    }
}

impl From<u32> for ParamValue {
    fn from(value: u32) -> Self {
        Self::U32(value)
    }
}

impl From<i32> for ParamValue {
    fn from(value: i32) -> Self {
        Self::I32(value)
    }
}

#[derive(Debug, Clone)]
pub struct NamedParam {
    pub name: &'static str,
    pub value: ParamValue,
}

#[derive(Debug, Clone)]
pub struct NamedGlobalParam {
    pub name: &'static str,
    pub indexable: Box<dyn GPUIndexable>,
}

impl Clone for Box<dyn GPUIndexable> {
    fn clone(&self) -> Self {
        self.clone_box()
    }
}

#[derive(Debug, Clone)]
pub struct ShaderArg {
    pub name: &'static str,
    pub resource: Box<dyn GPUResource>,
}

impl Clone for Box<dyn GPUResource> {
    fn clone(&self) -> Self {
        self.clone_box()
    }
}

#[derive(Debug, Clone)]
pub struct KernelArguments {
    pub resources: Vec<ShaderArg>,
    pub parameters: Vec<NamedParam>,
    pub globals: Vec<NamedGlobalParam>,
}