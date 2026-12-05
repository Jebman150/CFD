
mod mesh;
mod topology;
mod geometry;
mod generation;
mod packed_mesh;

pub use mesh::Mesh;
pub use packed_mesh::*;
pub use topology::PatchID;

#[cfg(test)]
mod tests {
    use nalgebra::SVector;

    use super::*;

    #[test]
    fn test_1d_uniform_topology() {
        let mesh = Mesh::uniform_1d(0.0, 1.0, 10);

        assert_eq!(mesh.number_of_points(), 11);
        assert_eq!(mesh.number_of_faces(), 11);
        assert_eq!(mesh.number_of_cells(), 10);
        assert_eq!(mesh.boundary_patches.len(), 2);

        mesh.export_obj("../logs/mesh_generation/uniform_1d.obj", false).unwrap();
    }

    #[test]
    fn test_1d_uniform_geometry() -> anyhow::Result<()> {
        let mesh = Mesh::uniform_1d(0.0, 1.0, 10);

        assert_eq!(mesh.cell_geometries.len(), 10);
        assert_eq!(mesh.face_geometries.len(), 11);

        for cell in mesh.cell_geometries.iter() {
            assert!((cell.volume - 0.1).abs() < 1e-5);
        }

        for (i, cell) in mesh.cell_geometries.iter().enumerate() {
            let expected_center = SVector::<f32, 1>::new((i as f32 + 0.5) * 0.1);
            anyhow::ensure!(
                (cell.center - expected_center).abs().norm() < 1e-5,
                "Cell number {} is misplaced: Center {:?}, expected {:?}",
                i,
                cell.center,
                expected_center
            );
        }

        for (i, face) in mesh.face_geometries.iter().enumerate() {
            let expected_center = SVector::<f32, 1>::new(i as f32 * 0.1);
            anyhow::ensure!(
                (face.center - expected_center).abs().norm() < 1e-5,
                "Face number {} is misplaced: Center {:?}, expected {:?}",
                i,
                face.center,
                expected_center
            );
        }

        let left_boundary_patch = mesh.boundary_patches.iter().find(|patch| &patch.name == "Left boundary").unwrap();
        let right_boundary_patch = mesh.boundary_patches.iter().find(|patch| &patch.name == "Right boundary").unwrap();

        for face in left_boundary_patch.faces.iter().map(|id| &mesh.face_geometries[*mesh.face_indices.get(id).unwrap()]) {
            assert_eq!(face.normal.as_slice(), [-1.0]);
        }
        for face in right_boundary_patch.faces.iter().map(|id| &mesh.face_geometries[*mesh.face_indices.get(id).unwrap()]) {
            assert_eq!(face.normal.as_slice(), [1.0]);
        }

        let total_volume: f32 = mesh.cell_geometries
            .iter()
            .map(|cell| cell.volume)
            .sum();

        anyhow::ensure!(
            (total_volume - 1.0).abs() < 1e-5,
            "Total volume: {}, expected {} (diff {} > {})",
            total_volume,
            1.0f32,
            (total_volume - 1.0).abs(),
            1e-5f32
        );

        Ok(())
    }

    #[test]
    fn test_2d_uniform_topology() {
        let mesh = Mesh::uniform_2d([0.0, 1.0], [0.0, 1.0], 10);

        assert_eq!(mesh.number_of_points(), 11*11);
        assert_eq!(mesh.number_of_faces(), 11*10*2);
        assert_eq!(mesh.number_of_cells(), 10*10);
        assert_eq!(mesh.boundary_patches.len(), 2*2);

        mesh.export_obj("../logs/mesh_generation/uniform_2d.obj", false).unwrap();
    }
}