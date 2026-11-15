use crate::discretization::buffer_storage_layout::Axis;


#[derive(Debug, Clone)]
pub struct SimulationSettings {
    pub domain: Domain,
    pub grid: Grid,
    pub discretization_scheme: DiscretizationScheme,
    pub time_integrator: TimeIntegrator,
    pub device: Device,
}

impl Default for SimulationSettings {
    fn default() -> Self {
        Self {
            domain: Domain::new([0.0, 1.0], [0.0, 1.0]),
            grid: Grid::new(30, 30),
            discretization_scheme: DiscretizationScheme::StaggeredGrid,
            time_integrator: TimeIntegrator::ForwardEuler,
            device: Device::CPU
        }
    }
}


#[derive(Debug, Clone)]
pub struct Grid {
    pub nx: usize,
    pub ny: usize,
}

impl Grid {
    pub fn new(nx: usize, ny: usize) -> Self {
        Self {
            nx,
            ny
        }
    }

    pub fn get_pos_in_domain(&self, x: usize, y: usize, domain: &Domain) -> (f32, f32) {
        let x_frac = x as f32 / self.nx as f32;
        let y_frac = y as f32 / self.ny as f32;
        (
            domain.x_range[0] + domain.get_x_range() * x_frac,
            domain.y_range[0] + domain.get_y_range() * y_frac,
        )
    }
}

#[derive(Debug, Clone)]
pub struct Domain {
    pub x_range: [f32; 2],
    pub y_range: [f32; 2],
}

impl Domain {
    pub fn new(x: [f32; 2], y: [f32; 2]) -> Self {
        Self {
            x_range: x,
            y_range: y
        }
    }

    pub fn get_x_range(&self) -> f32 {
        self.x_range[1] - self.x_range[0]
    }

    pub fn get_y_range(&self) -> f32 {
        self.y_range[1] - self.y_range[0]
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DiscretizationScheme {
    StaggeredGrid
}

impl DiscretizationScheme {
    pub fn scalar_idx_to_domain_pos(&self, i: usize, grid: &Grid, domain: &Domain) -> (f32, f32) {
        match self {
            DiscretizationScheme::StaggeredGrid => {
                let (x_idx, y_idx) = (i % grid.nx, i / grid.nx);
                let (x_frac, y_frac) = ((x_idx as f32 + 0.5) / grid.nx as f32, (y_idx as f32 + 0.5) as f32 / grid.ny as f32);
                (
                    domain.x_range[0] + domain.get_x_range() * x_frac,
                    domain.y_range[0] + domain.get_y_range() * y_frac,
                )
            },
        }
    }

    pub fn vector_idx_to_domain_pos(&self, i: usize, grid: &Grid, domain: &Domain, axis: Axis) -> (f32, f32) {
        match self {
            DiscretizationScheme::StaggeredGrid => {
                let (width, height) = match axis {
                    Axis::X => (grid.nx + 1, grid.ny),
                    Axis::Y => (grid.nx, grid.ny + 1),
                };

                assert!(i < width * height);

                let x_idx = i % width;
                let y_idx = i / width;

                let (x_frac, y_frac) = match axis {
                    Axis::X => (
                        x_idx as f32 / grid.nx as f32,
                        (y_idx as f32 + 0.5) / grid.ny as f32,
                    ),
                    Axis::Y => (
                        (x_idx as f32 + 0.5) / grid.nx as f32,
                        y_idx as f32 / grid.ny as f32,
                    ),
                };

                (
                    domain.x_range[0] + domain.get_x_range() * x_frac,
                    domain.y_range[0] + domain.get_y_range() * y_frac,
                )
            },
        }
    }
}

#[derive(Debug, Clone)]
pub enum TimeIntegrator {
    ForwardEuler
}

#[derive(Debug, Clone)]
pub enum Device {
    GPU,
    CPU
}