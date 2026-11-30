
use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::hash::Hash;

use crate::mesh::Mesh;
use crate::mesh::mesh::PointID;


impl<const D: usize> Mesh<D> {
    pub fn export_obj(
        &self,
        path: &str,
        boundary_only: bool,
    ) -> io::Result<()>
    where
        PointID: Eq + Hash,
    {
        if D == 1 {
            return self.export_1d_extruded_obj(path, 1.0/self.cells.len() as f32, 1.0/self.cells.len() as f32);
        }
        if D != 2 && D != 3 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "OBJ export supports only 1D, 2D and 3D meshes",
            ));
        }

        let file = File::create(path)?;
        let mut out = BufWriter::new(file);

        writeln!(out, "# Mesh export")?;
        writeln!(out, "# Points: {}", self.points.len())?;
        writeln!(out, "# Faces: {}", self.faces.len())?;

        // Map PointID -> OBJ vertex index
        let mut point_indices = HashMap::new();

        // Export vertices
        for (i, point) in self.points.iter().enumerate() {
            point_indices.insert(point.id, i + 1);

            let x = point.position.data.0[0][0];
            let y = if D > 1 {
                point.position.data.0[0][1]
            } else {
                0.0
            };
            let z = if D > 2 {
                point.position.data.0[0][2]
            } else {
                0.0
            };

            writeln!(out, "v {} {} {}", x, y, z)?;
        }

        // Export faces
        for face in self.faces.iter() {
            if boundary_only && face.neighbour.is_some() {
                continue;
            }

            let indices: Vec<usize> = face
                .points
                .iter()
                .map(|id| {
                    point_indices.get(id).copied().ok_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            "Face references an unknown point",
                        )
                    })
                })
                .collect::<io::Result<_>>()?;

            if D == 2 {
                write!(out, "l")?;

                for index in indices {
                    write!(out, " {}", index)?;
                }

                writeln!(out)?;
            } else {
                write!(out, "f")?;

                for index in indices {
                    write!(out, " {}", index)?;
                }

                writeln!(out)?;
            }
        }

        out.flush()
    }

    fn export_1d_extruded_obj(
        &self,
        path: &str,
        height: f32,
        depth: f32,
    ) -> std::io::Result<()> {
        use std::fs::File;
        use std::io::{BufWriter, Write};

        if height <= 0.0 || depth <= 0.0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "Height and depth must be positive",
            ));
        }

        let file = File::create(path)?;
        let mut out = BufWriter::new(file);

        writeln!(out, "# Extruded 1D mesh")?;
        writeln!(out, "# Cells: {}", self.cells.len())?;

        let mut vertex_index = 1usize;
        let half_height = height / 2.0;
        let half_depth = depth / 2.0;

        for cell in self.cells.iter() {
            // Get the two endpoints of the cell.
            let mut positions = Vec::new();

            for face_id in &cell.faces {
                let face = &self.faces[*self.face_indices.get(face_id)
                    .ok_or_else(|| std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "Cell references an unknown face",
                    ))?];

                let point_id = *face.points.first()
                    .ok_or_else(|| std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "Face has no points",
                    ))?;

                let point = &self.points[*self.point_indices.get(&point_id)
                    .ok_or_else(|| std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "Face references an unknown point",
                    ))?];

                positions.push(point.position.data.0[0][0]);
            }

            if positions.len() != 2 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "A 1D cell must have exactly two faces",
                ));
            }

            let x0 = positions[0].min(positions[1]);
            let x1 = positions[0].max(positions[1]);

            // Eight vertices of the cuboid.
            let vertices = [
                [x0, -half_height, -half_depth],
                [x1, -half_height, -half_depth],
                [x1,  half_height, -half_depth],
                [x0,  half_height, -half_depth],

                [x0, -half_height,  half_depth],
                [x1, -half_height,  half_depth],
                [x1,  half_height,  half_depth],
                [x0,  half_height,  half_depth],
            ];

            for v in vertices {
                writeln!(out, "v {} {} {}", v[0], v[1], v[2])?;
            }

            let b = vertex_index;

            // Six faces of the cuboid.
            let faces = [
                [b,     b+3, b+2, b+1], // Bottom
                [b+4,   b+5, b+6, b+7], // Top
                [b,     b+1, b+5, b+4], // Front
                [b+2,   b+3, b+7, b+6], // Back
                [b,     b+4, b+7, b+3], // Left
                [b+1,   b+2, b+6, b+5], // Right
            ];

            for f in faces {
                writeln!(
                    out,
                    "f {} {} {} {}",
                    f[0], f[1], f[2], f[3]
                )?;
            }

            vertex_index += 8;
        }

        out.flush()
    }
}
