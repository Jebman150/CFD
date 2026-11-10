use crate::{simulation_compilation::discretization::DiscretizationIR, simulation_description::{SimulationDescription, discretization::DiscretizationScheme, domain::Domain}};

pub mod discretization;


pub struct SimulationCompiler {

}

impl SimulationCompiler {
    pub fn new() -> Self {
        Self {

        }
    }

    pub fn compile_simulation(&self, description: SimulationDescription) {
        if let Err(msg) = description.validate() {
            tracing::error!("Invalid simulation description: \n{}", msg);
            return;
        }

        let disc_ir = Self::create_discretization(&description.domain, &description.discretization);
        disc_ir.log();
    


    }

    fn create_discretization(domain: &Domain, discretization_scheme: &DiscretizationScheme) -> DiscretizationIR {
        match discretization_scheme {
            DiscretizationScheme::StaggeredGrid { resolution } => {
                discretization::staggered_grid::generate_staggered_grid_ir(domain, resolution)
            },
        }
    }
}

// TODO: Discretization compilation
//
// 1. Keep DiscretizationIR as the mathematical description:
//    - Spaces
//    - Fields
//    - Operators
//
// 2. Generate DiscretizationCapabilities from DiscretizationIR:
//    - Expose available fields and their types/locations.
//    - Expose available operators and their input/output signatures.
//    - Allow numerical modules to declare and resolve requirements.
//
// 3. Implement GPU lowering:
//    - Map FieldDefinitions to GPU resources (GPUArrays).
//    - Create a GpuFieldRegistry mapping FieldIds to GPU resource IDs.
//    - Implement GPU operator implementations.
//
// 4. Distinguish two operator implementation types:
//    - Materialized: compute shader + output GPU resource(s).
//    - Inline: shader function/code included in consuming shaders.
//    - Example: divergence = materialized; interpolation = inline.
//
// 5. Implement GpuOperatorRegistry:
//    - Map OperatorIds to their GPU implementations.
//    - Keep implementations separate from individual invocations.
//
// 6. Integrate with workflow compilation:
//    - Resolve operator implementations.
//    - Resolve input/output GPU resources.
//    - Create dispatches, bind groups and resource dependencies.
//    - Support inline shader code in consuming kernels.
//
// 7. Keep GPU state and resource ownership in the GPU resource manager.
//    - GpuDiscretization contains metadata/registries, not CPU-side simulation state.
//
// Initial milestone:
//    Compile a 2D MAC-grid DiscretizationIR into:
//    - Pressure GPU field (Nx × Ny)
//    - U GPU field ((Nx + 1) × Ny)
//    - V GPU field (Nx × (Ny + 1))
//    - Divergence compute implementation
//    - Gradient compute implementation
//    - Interpolation inline shader implementation
//
// Avoid automatic kernel fusion for now. Get explicit materialized
// and inline implementations working first.