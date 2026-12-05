use plotters::prelude::*;
use std::error::Error;
use std::path::Path;

pub fn plot_scalar<P: AsRef<Path>>(
    data: &[f32],
    nx: usize,
    ny: usize,
    path: P,
) -> Result<(), Box<dyn Error>> {
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }

    if nx == 0 || ny == 0 || data.len() != nx * ny {
        return Err(format!("Invalid scalar dimensions or data length (got {}, expected {})", data.len(), nx * ny).into());
    }

    if data.iter().any(|v| !v.is_finite()) {
        return Err("Scalar data contains non-finite values".into());
    }

    let min = data.iter().copied().fold(f32::INFINITY, f32::min);
    let max = data.iter().copied().fold(f32::NEG_INFINITY, f32::max);

    let root = BitMapBackend::new(path, (1000, 700))
        .into_drawing_area();

    let (plot_area, legend_area) = root.split_horizontally(850);

    root.fill(&WHITE)?;

    let mut chart = ChartBuilder::on(&plot_area)
        .caption("Scalar Field", ("sans-serif", 25))
        .margin(20)
        .build_cartesian_2d(
            0.0..nx as f64,
            0.0..ny as f64,
        )?;

    chart.configure_mesh()
        .disable_mesh()
        .x_desc("X")
        .y_desc("Y")
        .draw()?;

    for y in 0..ny {
        for x in 0..nx {
            let value = data[(ny - y - 1) * nx + x];

            let t = if max > min {
                ((value - min) / (max - min)) as f64
            } else {
                0.5
            };

            // Blue -> Cyan -> Green -> Yellow -> Red
            let color = HSLColor(
                0.66 * (1.0 - t),
                1.0,
                0.5,
            );

            chart.draw_series(std::iter::once(
                Rectangle::new(
                    [
                        (x as f64, (ny - y - 1) as f64),
                        ((x + 1) as f64, (ny - y) as f64),
                    ],
                    color.filled(),
                )
            ))?;
        }
    }

    // Draw magnitude colorbar.
    let min_magnitude = data
        .iter()
        .copied()
        .fold(f32::INFINITY, f32::min);

    let max_magnitude = data
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);

    let caption = format!(
        "Mag: {:.2} - {:.2}",
        min_magnitude,
        max_magnitude
    );

    let legend_area = legend_area.margin(40, 20, 20, 20);

    let mut legend = ChartBuilder::on(&legend_area)
        .caption(caption, ("sans-serif", 18))
        .build_cartesian_2d(
            0.0..1.0,
            0.0..max_magnitude as f64,
        )?;

    legend.configure_mesh()
        .disable_x_axis()
        .x_labels(0)
        .y_desc("Magnitude")
        .draw()?;

    legend.draw_series(
        (0..100).map(|i| {
            let t = i as f64 / 100.0;
            let y0 = t * max_magnitude as f64;
            let y1 = (t + 0.01) * max_magnitude as f64;

            Rectangle::new(
                [(0.0, y0), (1.0, y1)],
                HSLColor(0.66 * (1.0 - t), 1.0, 0.5).filled(),
            )
        })
    )?;

    root.present()?;

    Ok(())
}

pub fn plot_vector<P: AsRef<Path>>(
    data: &Vec<[f32; 2]>,
    nx: usize,
    ny: usize,
    path: P,
) -> Result<(), Box<dyn Error>> {
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }

    // U: (nx + 1, ny)
    // V: (nx, ny + 1)

    if nx == 0 || ny == 0 {
        return Err("Grid dimensions must be nonzero".into());
    }

    if data.len() != nx * ny {
        return Err("Invalid dimensions".into());
    }

    if data.iter().flatten().any(|v| !v.is_finite()) {
        return Err("Vector data contains non-finite values".into());
    }

    let mut magnitudes = Vec::with_capacity(nx * ny);
    let mut vectors = Vec::with_capacity(nx * ny);

    // Interpolate face-centered values to cell centers.
    for y in 0..ny {
        for x in 0..nx {
            //let u_left = data[y * (nx + 1) + x][0];
            //let u_right = data[y * (nx + 1) + x + 1][0];

            //let v_bottom = data[y * nx + x][1];
            //let v_top = data[(y + 1) * nx + x][1];

            let u = data[y * nx + x][0];//(u_left + u_right) * 0.5;
            let v = data[y * nx + x][1];//(v_bottom + v_top) * 0.5;

            vectors.push((u, v));
            magnitudes.push(u.hypot(v));
        }
    }

    let max_magnitude = magnitudes
        .iter()
        .copied()
        .fold(0.0_f32, f32::max);

    let root = BitMapBackend::new(path, (1000, 700))
        .into_drawing_area();

    root.fill(&WHITE)?;

    // Reserve space for the plot and legend.
    let (plot_area, legend_area) = root.split_horizontally(850);

    let mut chart = ChartBuilder::on(&plot_area)
        .caption("Staggered Vector Field", ("sans-serif", 25))
        .margin(20)
        .build_cartesian_2d(
            0.0..nx as f64,
            0.0..ny as f64,
        )?;

    chart.configure_mesh()
        .disable_mesh()
        .x_desc("X")
        .y_desc("Y")
        .draw()?;

    // Draw magnitude heatmap.
    for y in 0..ny {
        for x in 0..nx {
            let i = y * nx + x;

            let t = if max_magnitude > 0.0 {
                (magnitudes[i] / max_magnitude) as f64
            } else {
                0.0
            };

            let color = HSLColor(
                0.66 * (1.0 - t),
                1.0,
                0.5,
            );

            chart.draw_series(std::iter::once(
                Rectangle::new(
                    [
                        (x as f64, y as f64),
                        ((x + 1) as f64, (y + 1) as f64),
                    ],
                    color.mix(0.35).filled(),
                )
            ))?;
        }
    }

    // Scale arrows relative to the largest magnitude.
    let scale = if max_magnitude > 0.0 {
        0.8 / max_magnitude as f64
    } else {
        0.0
    };

    let arrow_head = 0.12_f64;

    // Draw interpolated cell-centered vectors.
    for y in 0..ny {
        for x in 0..nx {
            let i = y * nx + x;

            let (u, v) = vectors[i];

            let start_x = x as f64 + 0.5;
            let start_y = y as f64 + 0.5;

            let dx = u as f64 * scale;
            let dy = v as f64 * scale;

            let end_x = start_x + dx;
            let end_y = start_y + dy;

            let angle = dy.atan2(dx);

            let arrow_angle = 25.0_f64.to_radians();

            let left_angle = angle + std::f64::consts::PI - arrow_angle;
            let right_angle = angle + std::f64::consts::PI + arrow_angle;

            let left = (
                end_x + arrow_head * left_angle.cos(),
                end_y + arrow_head * left_angle.sin(),
            );

            let right = (
                end_x + arrow_head * right_angle.cos(),
                end_y + arrow_head * right_angle.sin(),
            );

            chart.draw_series(std::iter::once(
                PathElement::new(
                    vec![
                        (start_x, start_y),
                        (end_x, end_y),
                    ],
                    BLACK.stroke_width(1),
                )
            ))?;

            chart.draw_series(std::iter::once(
                PathElement::new(
                    vec![left, (end_x, end_y), right],
                    BLACK.stroke_width(1),
                )
            ))?;
        }
    }

    // Draw magnitude colorbar.
    let min_magnitude = magnitudes
        .iter()
        .copied()
        .fold(f32::INFINITY, f32::min);

    let max_magnitude = magnitudes
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);

    let caption = format!(
        "Mag: {:.2} - {:.2}",
        min_magnitude,
        max_magnitude
    );

    let legend_area = legend_area.margin(40, 20, 20, 20);

    let mut legend = ChartBuilder::on(&legend_area)
        .caption(caption, ("sans-serif", 18))
        .build_cartesian_2d(
            0.0..1.0,
            0.0..max_magnitude as f64,
        )?;

    legend.configure_mesh()
        .disable_x_axis()
        .x_labels(0)
        .y_desc("Magnitude")
        .draw()?;

    legend.draw_series(
        (0..100).map(|i| {
            let t = i as f64 / 100.0;
            let y0 = t * max_magnitude as f64;
            let y1 = (t + 0.01) * max_magnitude as f64;

            Rectangle::new(
                [(0.0, y0), (1.0, y1)],
                HSLColor(0.66 * (1.0 - t), 1.0, 0.5).filled(),
            )
        })
    )?;

    

    root.present()?;

    Ok(())
}

