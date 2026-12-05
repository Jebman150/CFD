use crate::{assertions::assert_fields_close, operations::common::mesh::pack_mesh};
use cfd::*;
use nalgebra::SVector;

use rstest::*;

use crate::common::cpu_backend;
use crate::operations::common::{
    mesh::*

};

mod cases;

use cases::*;

#[rstest]
#[case::constant(constant_scalar_interpolation_case())]
#[case::linear(linear_scalar_interpolation_case())]
fn interpolate_1d(
    cpu_backend: CPUBackend,
    mesh_1d: Mesh<1>,
    #[case] case: InterpolationCase<1, 1>,
) -> anyhow::Result<()> {
    test_interpolation(
        &cpu_backend,
        &mesh_1d,
        &case,
    )
}

#[rstest]
#[case::constant(constant_vector_interpolation_case())]
//#[case::linear(linear_vector_interpolation_case())]
fn interpolate_2d_vector(
    cpu_backend: CPUBackend,
    mesh_2d: Mesh<2>,
    #[case] case: InterpolationCase<2, 2>,
) -> anyhow::Result<()> {
    test_interpolation(
        &cpu_backend,
        &mesh_2d,
        &case,
    )
}

pub fn test_interpolation<B, const D: usize, const TD: usize>(
    backend: &B,
    mesh: &Mesh<D>,
    case: &InterpolationCase<D, TD>,
) -> anyhow::Result<()>
where
    B: FvcOperations + FieldOperations,
{
    let packed = pack_mesh(backend, mesh);

    let field = backend.upload(&case.field);
    let ghost_cells = backend.upload(&case.ghost_cells);

    let mut output = backend.allocate_with(mesh.number_of_faces(), SVector::<f32, TD>::zeros());

    backend.interpolate_cell_to_face(
        &packed,
        &field,
        &ghost_cells,
        &mut output,
    )?;

    let actual = backend.download(&output);

    
    if let Err(err) = assert_fields_close(
        &actual,
        &case.expected,
        case.tolerance,
        |a| a.norm()
    ) {
        println!("Interpolation problem {} failed:", case.name);
        println!("Number of cells: {:?}", mesh.number_of_cells());
        println!("Tolerance: {:.2?}", case.tolerance);
        println!("Input: {:.*?}", 6, case.field);
        return Err(err);
    }
    
    Ok(())
}