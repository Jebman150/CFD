use cfd::*;
use rstest::fixture;



#[fixture]
pub fn mesh_1d() -> Mesh<1> {
    Mesh::uniform_1d(0.0, 1.0, 16)
}

#[fixture]
pub fn mesh_2d() -> Mesh<2> {
    Mesh::uniform_2d([0.0, 1.0], [0.0, 1.0], 16)
}

pub fn pack_mesh<B, const D: usize>(
    backend: &B,
    mesh: &Mesh<D>,
) -> PackedMesh<B, D>
where 
    B: FieldOperations
{
    PackedMesh::from_mesh(backend, mesh)
}