use crate::{CellLocation, FieldOperations, Mesh, backend::{BackendStorage, cpu::CPUStorage}};



pub const INVALID_INDEX: u32 = u32::MAX;

pub struct PackedMesh<B: BackendStorage, const D: usize> {
    pub num_cells: usize,
    pub num_faces: usize,
    pub num_boundary_faces: usize,

    // Cell geometry
    pub cell_centers: B::Storage<nalgebra::SVector<f32, D>>,
    pub cell_volumes: B::Storage<f32>,

    // Face geometry
    pub face_centers: B::Storage<nalgebra::SVector<f32, D>>,
    pub face_area_vectors: B::Storage<nalgebra::SVector<f32, D>>,
    pub face_normals: B::Storage<nalgebra::SVector<f32, D>>,
    pub face_area: B::Storage<f32>,

    // Face topology
    pub owners: B::Storage<u32>,
    pub neighbours: B::Storage<u32>,

    // Cell topology
    pub cell_face_connectivity: CellFaceConnectivity<B>,

    // Optional boundary metadata
    pub boundary_face_indices: B::Storage<u32>,
    pub face_to_ghost: B::Storage<u32>,
    pub ghost_cell_centers: B::Storage<nalgebra::SVector<f32, D>>,
    pub face_to_patch: B::Storage<u32>,
}

impl<B: BackendStorage + FieldOperations, const D: usize> PackedMesh<B, D> {
    pub fn from_mesh(backend: &B, mesh: &Mesh<D>) -> Self {
        let cell_centers = mesh.cell_geometries.iter().map(|g| g.center).collect::<Vec<nalgebra::SMatrix<f32, D, 1>>>();
        let cell_volumes = mesh.cell_geometries.iter().map(|g| g.volume).collect::<Vec<f32>>();
        
        let face_centers = mesh.face_geometries.iter().map(|g| g.center).collect::<Vec<nalgebra::SMatrix<f32, D, 1>>>();
        let face_area_vectors = mesh.face_geometries.iter().map(|g| g.area * g.normal).collect::<Vec<nalgebra::SMatrix<f32, D, 1>>>();
        let face_area = mesh.face_geometries.iter().map(|g| g.area).collect::<Vec<f32>>();
        let face_normal = mesh.face_geometries.iter().map(|g| g.normal).collect::<Vec<nalgebra::SVector<f32, D>>>();

        let owners = mesh.faces.iter().map(|f| mesh.get_cell_index(&f.owner) as u32).collect::<Vec<u32>>();
        let neighbours = mesh.faces.iter().map(|f| {
                match &f.neighbour {
                    Some(n) => mesh.get_cell_index(n) as u32,
                    None => INVALID_INDEX
                }
            }).collect::<Vec<u32>>();

        let mut boundary_faces = Vec::new();
        let mut face_to_patch = Vec::new();
        let face_to_ghost = mesh.ghost_cell_indices.iter().map(|(f, c)| {
                let idx = mesh.get_face_index(f);
                boundary_faces.push(idx as u32);
                let patch = mesh.faces[idx].patch.expect("Boundary face has no patch!");
                let patch_idx = mesh.patch_indices.get(&patch).expect("Boundary patch has no index!");
                face_to_patch.push(*patch_idx as u32);
                *c as u32
            }).collect::<Vec<u32>>();
        let ghost_cell_centers = mesh.ghost_cells.iter().map(|g| g.center).collect::<Vec<nalgebra::SMatrix<f32, D, 1>>>();

        Self {
            num_cells: mesh.number_of_cells(),
            num_faces: mesh.number_of_faces(),
            num_boundary_faces: mesh.ghost_entity_count::<CellLocation>(),
            cell_centers: backend.upload(&cell_centers),
            cell_volumes: backend.upload(&cell_volumes),
            face_centers: backend.upload(&face_centers),
            face_area_vectors: backend.upload(&face_area_vectors),
            face_normals: backend.upload(&face_normal),
            face_area: backend.upload(&face_area),
            owners: backend.upload(&owners),
            neighbours: backend.upload(&neighbours),
            cell_face_connectivity: CellFaceConnectivity::from_mesh(backend, mesh),
            boundary_face_indices: backend.upload(&boundary_faces),
            face_to_ghost: backend.upload(&face_to_ghost),
            ghost_cell_centers: backend.upload(&ghost_cell_centers),
            face_to_patch: backend.upload(&face_to_patch)
        }
    }
}

pub struct CellFaceConnectivity<B: BackendStorage> {
    pub offsets: B::Storage<u32>,
    pub face_indices: B::Storage<u32>,
    pub face_signs: B::Storage<i8>,
}

impl<B: BackendStorage + FieldOperations> CellFaceConnectivity<B> {
    pub fn from_mesh<const D: usize>(backend: &B, mesh: &Mesh<D>) -> Self {
        let mut offsets = Vec::new();
        let mut face_indices = Vec::new();
        let mut face_signs = Vec::new();

        for cell in mesh.cells.iter() {
            offsets.push(face_indices.len() as u32);
            offsets.push((face_indices.len() + cell.faces.len()) as u32);

            for f in cell.faces.iter() {
                let index = mesh.get_face_index(f);
                face_indices.push(index as u32);
                if mesh.faces[index].owner == cell.id {
                    face_signs.push(1);
                } else {
                    face_signs.push(-1);
                }
            }
        }


        Self {
            offsets: backend.upload(&offsets),
            face_indices: backend.upload(&face_indices),
            face_signs: backend.upload(&face_signs),
        }
    }
}

impl<const D: usize, B: BackendStorage<Storage<f32> = CPUStorage<f32>, Storage<u32> = CPUStorage<u32>, Storage<nalgebra::SVector<f32, D>> = CPUStorage<nalgebra::SVector<f32, D>>, Storage<i8> = CPUStorage<i8>>> std::fmt::Debug for PackedMesh<B, D> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PackedMesh")
            .field("\nnum_cells", &self.num_cells)
            .field("\nnum_faces", &self.num_faces)
            .field("\nnum_boundary_faces", &self.num_boundary_faces)
            .field("\ncell_centers", &self.cell_centers.get_values())
            .field("\ncell_volumes", &self.cell_volumes.get_values())
            .field("\nface_centers", &self.face_centers.get_values())
            .field("\nface_area_vectors", &self.face_area_vectors.get_values())
            .field("\nowners", &self.owners.get_values())
            .field("\nneighbours", &self.neighbours.get_values())
            .field("\ncell_face_connectivity", &self.cell_face_connectivity)
            .field("\nboundary_face_indices", &self.boundary_face_indices.get_values())
            .field("\nface_to_ghost", &self.face_to_ghost.get_values())
            .field("\nghost_cell_centers", &self.ghost_cell_centers.get_values())
            .field("\nface_patch_index", &self.face_to_patch.get_values())
            .finish()
    }
}

impl<B: BackendStorage<Storage<u32> = CPUStorage<u32>, Storage<i8> = CPUStorage<i8>>> std::fmt::Debug for CellFaceConnectivity<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CellFaceConnectivity")
            .field("\noffsets", &self.offsets.get_values())
            .field("\nface_indices", &self.face_indices.get_values())
            .field("\nface_signs", &self.face_signs.get_values())
            .finish()
    }
}