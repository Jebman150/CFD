use crate::ParamValue;

#[derive(Debug)]
pub struct KernelDefinition {
    pub name: &'static str,
    pub entry: &'static str,
    pub workgroup_size: (u32, u32, u32),
    pub interface: KernelInterface,
    pub function: &'static str,
}

#[derive(Debug)]
pub struct KernelInterface {
    pub resources: Vec<KernelResource>,
    pub parameters: Vec<KernelParameter>,
}

#[derive(Debug)]
pub struct KernelResource {
    pub name: &'static str,
    pub access: ResourceAccess,
    pub element_type: ElementType,
}

#[derive(Debug)]
pub struct KernelParameter {
    pub name: &'static str,
    pub ty: ElementType,
    pub scope: ParameterScope,
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum ResourceAccess {
    ReadOnly,
    ReadWrite,
}

impl ResourceAccess {
    pub fn to_wgsl(&self) -> &'static str {
        match self {
            ResourceAccess::ReadOnly => "read",
            ResourceAccess::ReadWrite => "read_write"
        }
    }
}

#[derive(Debug, PartialEq, Eq, Clone, Copy, strum_macros::EnumIter, Hash)]
pub enum ElementType {
    F32,
    U32,
    I32,
}

impl ElementType {
    pub fn to_wgsl(&self) -> &'static str {
        match self {
            ElementType::F32 => "f32",
            ElementType::I32 => "i32",
            ElementType::U32 => "u32",
        }
    }

    pub fn size_of(&self) -> usize {
        match self {
            ElementType::F32 => std::mem::size_of::<f32>(),
            ElementType::I32 => std::mem::size_of::<i32>(),
            ElementType::U32 => std::mem::size_of::<u32>(),
        }
    }

    pub fn matches<'a>(&self, value: &'a ParamValue) -> anyhow::Result<&'a [u8]> {
        match (value, self) {
            (ParamValue::F32(val), ElementType::F32) => Ok(bytemuck::bytes_of(val)),
            (ParamValue::I32(val), ElementType::I32) => Ok(bytemuck::bytes_of(val)),
            (ParamValue::U32(val), ElementType::U32) => Ok(bytemuck::bytes_of(val)),
            _ => Err(anyhow::Error::msg(format!("Types did not match! ({:?} != {:?})", value, self))),
        }
    }
}

impl From<f32> for ElementType {
    fn from(_: f32) -> Self {
        Self::F32
    }
}

impl From<u32> for ElementType {
    fn from(_: u32) -> Self {
        Self::U32
    }
}

impl From<i32> for ElementType {
    fn from(_: i32) -> Self {
        Self::I32
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, strum_macros::EnumIter)]
pub enum ParameterScope {
    Local,
    Global,
}