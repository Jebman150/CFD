use crate::{execution_planner::execution_plan::BufferID, simulation_program::cpu::{cpu_execution_context::CPUExecutionContext, cpu_program::CPUKernel}};



pub struct InterpolationKernel {
    input: BufferID,
    output: BufferID,
}

impl InterpolationKernel {
    pub fn new(inputs: &[BufferID], output: BufferID) -> Self {
        Self {
            input: *inputs.get(0).expect("Expected input for divergence kernel!"),
            output: output,
        }
    }

    fn get_indices(
        index: usize,
        source_dimensions: usize,
        target_dimensions: usize,
    ) -> (usize, usize) {
        if source_dimensions == target_dimensions {
            return (index, index);
        }

        if source_dimensions < target_dimensions {
            (
                index.saturating_sub(1).min(source_dimensions - 1),
                index.min(source_dimensions - 1),
            )
        } else {
            (
                index.min(source_dimensions - 1),
                (index + 1).min(source_dimensions - 1),
            )
        }
    }

    fn interpolate_axis(
        input: &[f32],
        output: &mut [f32],
        source_size: [usize; 2],
        target_size: [usize; 2],
        axis: usize,
    ) {
        let source_width = source_size[0];
        let target_width = target_size[0];

        let source_height = source_size[1];
        let target_height = target_size[1];

        match axis {
            0 => {
                for y in 0..source_height {
                    for x in 0..target_width {
                        let (left, right) = Self::get_indices(
                            x,
                            source_width,
                            target_width,
                        );

                        let left_idx = y * source_width + left;
                        let right_idx = y * source_width + right;

                        let target_idx = y * target_width + x;

                        output[target_idx] =
                            0.5 * (input[left_idx] + input[right_idx]);
                    }
                }
            }
            1 => {
                for y in 0..target_height {
                    for x in 0..source_width {
                        let (top, bottom) = Self::get_indices(
                            y,
                            source_height,
                            target_height,
                        );

                        let top_idx = top * source_width + x;
                        let bottom_idx = bottom * source_width + x;

                        let target_idx = y * source_width + x;

                        output[target_idx] =
                            0.5 * (input[top_idx] + input[bottom_idx]);
                    }
                }
            }
            _ => unreachable!(),
        }
    }

    fn interpolate_component(
        &self,
        input: &[f32],
        output: &mut [f32],
        source_size: [usize; 2],
        target_size: [usize; 2],
    ) {
        assert!(source_size[0].abs_diff(target_size[0]) <= 1);
        assert!(source_size[1].abs_diff(target_size[1]) <= 1);

        if source_size == target_size {
            tracing::info!("Dimension requirement for component met ({:?} == {:?}) - copying directily..", source_size, target_size);
            output.copy_from_slice(input);
            return;
        }

        let intermediate_size = [
            target_size[0],
            source_size[1],
        ];

        let mut intermediate =
            vec![0.0; intermediate_size[0] * intermediate_size[1]];

        Self::interpolate_axis(
            input,
            &mut intermediate,
            source_size,
            intermediate_size,
            0,
        );

        if intermediate_size == target_size {
            tracing::info!("Dimension requirement for component met ({:?} == {:?}) - copying intermediate result..", intermediate_size, target_size);
            output.copy_from_slice(&intermediate);
            return;
        }

        Self::interpolate_axis(
            &intermediate,
            output,
            intermediate_size,
            target_size,
            1,
        );
    }
}

impl CPUKernel for InterpolationKernel {
    fn execute(
        &self,
        context: &mut CPUExecutionContext
    )-> anyhow::Result<()> {
        let input_buf = context.get_buffer_ref(&self.input).clone();
        let output_buf = context.get_buffer_mut(&self.output);

        assert_eq!(input_buf.components.len(), output_buf.components.len());

        for (i, (input, output)) in input_buf.components.iter().zip(output_buf.components.iter_mut()).enumerate() {
            let input_size = input_buf.dimensions[i];
            let output_size = output_buf.dimensions[i];

            self.interpolate_component(input, output, input_size, output_size);
        }

        Ok(())
    }
}