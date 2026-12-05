use std::collections::HashMap;

use nalgebra::SVector;

use crate::mesh::{Mesh, geometry::*, topology::*};



impl Mesh<1> {
    pub fn uniform_1d(start: f32, end: f32, subdivisions: usize) -> Self {
        let dx = (end - start) / subdivisions as f32;
        let points: Vec<Point1D> = (0..(subdivisions+1))
            .map(|i| Point1D::new([start + dx * i as f32]))
            .collect();
        let point_indices = points.iter().enumerate().map(|(i, p)| (p.id, i)).collect();

        let cell_centers: Vec<SVector<f32, 1>> = points.iter()
            .zip(points.iter().skip(1))
            .map(|(x_i, x_i_plus_1)| x_i.position + (x_i_plus_1.position - x_i.position) / 2.0)
            .collect();

        let mut cells: Vec<Cell<1>> = (0..cell_centers.len()).map(|_| Cell::new()).collect();
        let cell_indices: HashMap<CellID, usize> = cells.iter().enumerate().map(|(i, c)| (c.id, i)).collect();

        let cell_geometries: Vec<CellGeometry<1>> = cell_centers.iter()
            .map(|center| 
                CellGeometry {
                    center: *center,
                    volume: dx,
                }
            )
            .collect();

        let mut boundary_patches = Vec::new();
        let mut patch_indices = HashMap::new();

        let mut left_patch = BoundaryPatch::new("Left boundary", vec![]);
        let mut right_patch = BoundaryPatch::new("Right boundary", vec![]);


        let mut face_geometries = Vec::new();
        let mut faces: Vec<Face> = Vec::new();
        let mut face_indices = HashMap::new();

        if let Some(first_cell) = cells.first_mut() {
            let boundary_face_left = Face::boundary_face(first_cell.id, vec![points[0].id], left_patch.id);
            first_cell.faces.push(boundary_face_left.id);
            left_patch.add_face(boundary_face_left.id);

            face_geometries.push(
                FaceGeometry {
                    center: points[0].position,
                    area: 1.0,
                    normal: SVector::from_row_slice(&[-1.0]),
                }
            );
            face_indices.insert(boundary_face_left.id, faces.len());
            faces.push(boundary_face_left);
        }
        
        for (i, j) in (0..cells.len()).zip(1..cells.len()) {
            let mid_point = &points[j];
            let face = Face::new(cells[i].id, vec![mid_point.id], Some(cells[j].id));
            cells[i].faces.push(face.id);
            cells[j].faces.push(face.id);
            face_geometries.push(
                FaceGeometry {
                    center: mid_point.position,
                    area: 1.0,
                    normal: SVector::from_row_slice(&[1.0]),
                }
            );
            face_indices.insert(face.id, faces.len());
            faces.push(face);
        }

        

        if let Some(last_cell) = cells.last_mut() {
            let boundary_face_right = Face::boundary_face(last_cell.id, vec![points[subdivisions].id], right_patch.id);
            last_cell.faces.push(boundary_face_right.id);
            right_patch.add_face(boundary_face_right.id);

            face_geometries.push(
                FaceGeometry {
                    center: points[subdivisions].position,
                    area: 1.0,
                    normal: SVector::from_row_slice(&[1.0]),
                }
            );
            face_indices.insert(boundary_face_right.id, faces.len());
            faces.push(boundary_face_right);
        }

        patch_indices.insert(left_patch.id, boundary_patches.len());
        boundary_patches.push(left_patch);
        patch_indices.insert(right_patch.id, boundary_patches.len());
        boundary_patches.push(right_patch);

        let mut ghost_cells = Vec::new();
        let mut ghost_cell_indices = HashMap::new();
        for patch in boundary_patches.iter() {
            for face in patch.faces.iter() {
                let face_idx = *face_indices.get(face).unwrap();
                let owner_idx = *cell_indices.get(&faces[face_idx].owner).unwrap();

                let face_center = face_geometries[face_idx].center;
                let owner_center = cell_geometries[owner_idx].center;

                ghost_cell_indices.insert(*face, ghost_cells.len());
                ghost_cells.push(GhostCellGeometry {
                    owner_cell: owner_idx,
                    face_cell: face_idx,
                    center: 2.0 * face_center - owner_center,
                });
            }
        }

        Self {
            points,
            faces,
            cells,

            cell_geometries,
            face_geometries,
            ghost_cells,

            cell_indices,
            face_indices,
            point_indices,
            ghost_cell_indices,
            patch_indices,

            boundary_patches
        }
    }
}

impl Mesh<2> {
    pub fn uniform_2d(
        x_range: [f32; 2],
        y_range: [f32; 2],
        subdivisions: usize,
    ) -> Self {
        assert!(subdivisions > 0, "Subdivisions must be greater than zero");
        assert!(x_range[1] > x_range[0]);
        assert!(y_range[1] > y_range[0]);

        let nx = subdivisions;
        let ny = subdivisions;

        let dx = (x_range[1] - x_range[0]) / nx as f32;
        let dy = (y_range[1] - y_range[0]) / ny as f32;

        // -------------------------------------------------
        // Points
        // -------------------------------------------------

        let mut points: Vec<Point2D> = Vec::new();

        for j in 0..=ny {
            for i in 0..=nx {
                let x = x_range[0] + i as f32 * dx;
                let y = y_range[0] + j as f32 * dy;

                points.push(Point2D::new([x, y]));
            }
        }

        let point_indices = points
            .iter()
            .enumerate()
            .map(|(i, p)| (p.id, i))
            .collect();

        // Convert grid coordinates into a point index.
        let point_index = |i: usize, j: usize| -> usize {
            j * (nx + 1) + i
        };

        // -------------------------------------------------
        // Cells
        // -------------------------------------------------

        let mut cells: Vec<Cell<2>> = (0..nx * ny)
            .map(|_| Cell::new())
            .collect();

        let cell_indices: HashMap<CellID, usize> = cells
            .iter()
            .enumerate()
            .map(|(i, c)| (c.id, i))
            .collect();

        // -------------------------------------------------
        // Cell geometries
        // -------------------------------------------------

        let cell_geometries: Vec<CellGeometry<2>> = (0..ny)
            .flat_map(|j| {
                (0..nx).map(move |i| {
                    CellGeometry {
                        center: SVector::<f32, 2>::new(
                            x_range[0] + (i as f32 + 0.5) * dx,
                            y_range[0] + (j as f32 + 0.5) * dy,
                        ),
                        volume: dx * dy,
                    }
                })
            })
            .collect();

        // -------------------------------------------------
        // Faces
        // -------------------------------------------------

        let mut faces: Vec<Face> = Vec::new();
        let mut face_geometries: Vec<FaceGeometry<2>> = Vec::new();

        let mut face_indices = HashMap::new();

        // Used to ensure that shared faces are created only once.
        //
        // The key consists of the two point indices defining
        // an edge, sorted to make the key independent of orientation.
        let mut edge_indices: HashMap<(usize, usize), usize> = HashMap::new();

        // Boundary face collections.
        let mut left_patch = BoundaryPatch::new("Left boundary", vec![]);
        let mut right_patch = BoundaryPatch::new("Right boundary", vec![]);
        let mut bottom_patch = BoundaryPatch::new("Bottom boundary", vec![]);
        let mut top_patch = BoundaryPatch::new("Top boundary", vec![]);

        // -------------------------------------------------
        // Generate cell faces
        // -------------------------------------------------

        for j in 0..ny {
            for i in 0..nx {
                let cell_index = j * nx + i;
                let cell_id = cells[cell_index].id;

                // Cell vertices in counter-clockwise order.
                let bl = point_index(i, j);
                let br = point_index(i + 1, j);
                let tr = point_index(i + 1, j + 1);
                let tl = point_index(i, j + 1);

                // Each edge is directed counter-clockwise.
                let edges = [
                    (bl, br), // Bottom
                    (br, tr), // Right
                    (tr, tl), // Top
                    (tl, bl), // Left
                ];

                for (p0_idx, p1_idx) in edges {
                    let key = if p0_idx < p1_idx {
                        (p0_idx, p1_idx)
                    } else {
                        (p1_idx, p0_idx)
                    };

                    // Check whether this edge already belongs
                    // to another cell.
                    if let Some(&face_index) = edge_indices.get(&key) {
                        // Existing face: this cell becomes
                        // the neighbour of the original owner.
                        let face = &mut faces[face_index];

                        face.neighbour = Some(cell_id);

                        cells[cell_index].faces.push(face.id);
                    } else {
                        // New face: this cell becomes its owner.
                        let p0 = &points[p0_idx];
                        let p1 = &points[p1_idx];

                        let mut face = Face::new(
                            cell_id,
                            vec![p0.id, p1.id],
                            None,
                        );

                        let face_id = face.id;
                        let face_index = faces.len();

                        // Face center.
                        let center = (p0.position + p1.position) / 2.0;

                        // Edge vector.
                        let edge = p1.position - p0.position;

                        // Face length.
                        let area = edge.norm();

                        // Outward normal for a counter-clockwise
                        // oriented cell boundary.
                        let normal = SVector::<f32, 2>::new(
                            edge[1] / area,
                            -edge[0] / area,
                        );

                        face_geometries.push(FaceGeometry {
                            center,
                            area,
                            normal,
                        });

                        face_indices.insert(face_id, face_index);
                        edge_indices.insert(key, face_index);

                        // Identify boundary faces.
                        if j == 0 && p0_idx == bl && p1_idx == br {
                            face.patch = Some(bottom_patch.id);
                            bottom_patch.add_face(face_id);
                        }

                        if i == nx - 1 && p0_idx == br && p1_idx == tr {
                            face.patch = Some(right_patch.id);
                            right_patch.add_face(face_id);
                        }

                        if j == ny - 1 && p0_idx == tr && p1_idx == tl {
                            face.patch = Some(top_patch.id);
                            top_patch.add_face(face_id);
                        }

                        if i == 0 && p0_idx == tl && p1_idx == bl {
                            face.patch = Some(left_patch.id);
                            left_patch.add_face(face_id);
                        }

                        faces.push(face);
                        cells[cell_index].faces.push(face_id);
                    }
                }
            }
        }

        // -------------------------------------------------
        // Boundary patches
        // -------------------------------------------------

        let mut patch_indices = HashMap::new();
        patch_indices.insert(left_patch.id, 0);
        patch_indices.insert(right_patch.id, 1);
        patch_indices.insert(bottom_patch.id, 2);
        patch_indices.insert(top_patch.id, 3);
        let boundary_patches = vec![
            left_patch,
            right_patch,
            bottom_patch,
            top_patch,
        ];

        // -------------------------------------------------
        // Generate ghost cells
        // -------------------------------------------------

        let mut ghost_cells = Vec::new();
        let mut ghost_cell_indices = HashMap::new();
        for patch in boundary_patches.iter() {
            for face in patch.faces.iter() {
                let face_idx = *face_indices.get(face).unwrap();
                let owner_idx = *cell_indices.get(&faces[face_idx].owner).unwrap();

                let face_center = face_geometries[face_idx].center;
                let owner_center = cell_geometries[owner_idx].center;

                ghost_cell_indices.insert(*face, ghost_cells.len());
                ghost_cells.push(GhostCellGeometry {
                    owner_cell: owner_idx,
                    face_cell: face_idx,
                    center: 2.0 * face_center - owner_center,
                });
            }
        }

        // -------------------------------------------------
        // Construct mesh
        // -------------------------------------------------

        Self {
            points,
            faces,
            cells,

            cell_geometries,
            face_geometries,
            ghost_cells,

            cell_indices,
            face_indices,
            point_indices,
            ghost_cell_indices,
            patch_indices,

            boundary_patches,
        }
    }
}