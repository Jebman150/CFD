
#[allow(dead_code)]
#[derive(Debug)]
pub struct WGPUContext {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue
}

impl WGPUContext {
    #[tracing::instrument]
    pub async fn new() -> anyhow::Result<Self> {
        tracing::debug!("Creating GPU instance");
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            flags: Default::default(),
            memory_budget_thresholds: Default::default(),
            backend_options: Default::default(),
            display: None,
        });

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions::default())
            .await?;

        tracing::debug!("Found GPU adapter");

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_features: wgpu::Features::POLYGON_MODE_LINE,
                ..Default::default()
            })
            .await?;

        tracing::debug!("Found GPU device");

        Ok(Self {
            instance: instance,
            adapter: adapter,
            device: device,
            queue: queue,
        })
    }
}