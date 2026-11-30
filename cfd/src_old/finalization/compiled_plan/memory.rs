use std::{collections::HashMap, range::Range, sync::atomic::{AtomicU64, Ordering}};

use crate::{finalization::compiled_plan::data::CompiledBufferID, global_id};


global_id!(MemorySlotID);

pub struct MemoryPlan {
    pub slots: Vec<MemorySlot>,
    pub buffer_bindings: Vec<MemoryBinding>,
}

impl MemoryPlan {
    pub fn new() -> Self {
        Self {
            slots: Vec::new(),
            buffer_bindings: Vec::new(),
        }
    }

    pub fn request_slot(&mut self, buffer_id: CompiledBufferID, size: usize, start: u32, end: u32) {
        let free_slots = self.get_free_slots(start, end);
        
        if let Some(fitting_slot) = free_slots.iter().find(|slot| slot.physical_size >= size as u32) {
            self.buffer_bindings.push(MemoryBinding {
                buffer_id,
                slot_id: fitting_slot.id,
                duration: (start..end).into()
            });
            return;
        }

        let Some(free_slot) = free_slots.first() else {
            let new_slot = self.create_slot(size);
            self.buffer_bindings.push(MemoryBinding {
                buffer_id,
                slot_id: new_slot,
                duration: (start..end).into()
            });
            return;
        };

        self.set_slot_size(free_slot.id, size as u32);
        self.buffer_bindings.push(MemoryBinding {
            buffer_id,
            slot_id: free_slot.id,
            duration: (start..end).into()
        });
    }

    fn get_free_slots(&self, start: u32, end: u32) -> Vec<MemorySlot> {
        let desired_duration: Range<u32> = (start..end).into();
        let occupied = self.buffer_bindings.iter()
            .filter(|b| {
                b.duration.contains(&start) || b.duration.contains(&(end)) ||
                desired_duration.contains(&b.duration.start) || desired_duration.contains(&(b.duration.end))
            })
            .map(|b| b.slot_id)
            .collect::<Vec<MemorySlotID>>();

        self.slots.iter()
            .filter(|slot| !occupied.contains(&slot.id))
            .cloned()
            .collect()
    }

    fn set_slot_size(&mut self, slot_id: MemorySlotID, size: u32) {
        let Some(slot) = self.slots.iter_mut().find(|s| s.id == slot_id) else {
            panic!("Could not find slot?");
        };

        slot.physical_size = size;
    }

    fn create_slot(&mut self, size: usize) -> MemorySlotID {
        let id = MemorySlotID::new();
        self.slots.push(MemorySlot {
            id,
            physical_size: size as u32
        });
        id
    }

    pub fn extract_operands(&self) -> HashMap<CompiledBufferID, MemorySlotID> {
        self.buffer_bindings.iter()
            .map(|b| (
                b.buffer_id,
                b.slot_id
            )).collect()
    }
}

#[derive(Debug, Clone)]
pub struct MemorySlot {
    pub id: MemorySlotID,
    pub physical_size: u32,
}

pub struct MemoryBinding {
    pub buffer_id: CompiledBufferID,
    pub slot_id: MemorySlotID,
    pub duration: Range<u32>,
}

pub struct BufferAllocation {
    pub buffer_id: CompiledBufferID,
    pub start: usize,
    pub end: usize,
}

impl MemoryPlan {

    pub fn print(&self) {
        tracing::info!("Memory plan:");
        for slot in self.slots.iter() {
            tracing::info!(" Slot {}: {} elements", slot.id.0, slot.physical_size);
        }
        for binding in self.buffer_bindings.iter() {
            tracing::info!(" Binding to slot {} of buffer {}: [{} - {}]",
                binding.slot_id.0,
                binding.buffer_id.0,
                binding.duration.start,
                binding.duration.end
            );
        }
    }

    pub fn to_svg(&self) -> String {
        use std::fmt::Write;

        const ROW_HEIGHT: usize = 48;
        const LEFT_MARGIN: usize = 110;
        const TOP_MARGIN: usize = 60;
        const RIGHT_MARGIN: usize = 30;
        const BOTTOM_MARGIN: usize = 40;
        const SCALE: usize = 20;

        let max_instruction = self.buffer_bindings
            .iter()
            .map(|b| b.duration.end)
            .max()
            .unwrap_or(1)
            .max(1) as usize;

        let chart_width = max_instruction * SCALE;
        let width = LEFT_MARGIN + chart_width + RIGHT_MARGIN;
        let height = TOP_MARGIN
            + self.slots.len() * ROW_HEIGHT
            + BOTTOM_MARGIN;

        let mut svg = String::new();

        writeln!(
            svg,
            r#"<svg xmlns="http://www.w3.org/2000/svg"
                width="{width}" height="{height}"
                viewBox="0 0 {width} {height}">"#
        ).unwrap();

        writeln!(
            svg,
            r#"<rect width="100%" height="100%" fill="{}"/>"#,
            "#1e1e1e"
        ).unwrap();

        // Instruction grid
        for i in (0..=max_instruction).step_by(2) {
            let x = LEFT_MARGIN + i * SCALE;

            writeln!(
                svg,
                r#"<line x1="{x}" y1="{TOP_MARGIN}"
                    x2="{x}" y2="{}"
                    stroke="{}" stroke-width="1"/>"#,
                height - BOTTOM_MARGIN,
                "#444"
            ).unwrap();

            writeln!(
                svg,
                r#"<text x="{x}" y="35" fill="{}"
                    font-size="12" text-anchor="middle">{i}</text>"#,
                    "#aaa"
            ).unwrap();
        }

        // Slots
        for (index, slot) in self.slots.iter().enumerate() {
            let y = TOP_MARGIN + index * ROW_HEIGHT;

            writeln!(
                svg,
                r#"<text x="10" y="{}" fill="white"
                    font-size="13">Slot {}</text>"#,
                y + 22,
                slot.id.0
            ).unwrap();

            writeln!(
                svg,
                r#"<text x="10" y="{}" fill="{}"
                    font-size="10">{} elements</text>"#,
                y + 36,
                "#888",
                slot.physical_size
            ).unwrap();

            writeln!(
                svg,
                r#"<rect x="{LEFT_MARGIN}" y="{y}"
                    width="{chart_width}" height="{}"
                    fill="{}"/>"#,
                ROW_HEIGHT - 4,
                "#292929"
            ).unwrap();
        }

        // Bindings
        for binding in &self.buffer_bindings {
            let slot_index = match self.slots.iter()
                .position(|s| s.id == binding.slot_id)
            {
                Some(index) => index,
                None => continue,
            };

            let x = LEFT_MARGIN
                + binding.duration.start as usize * SCALE;

            let width = (binding.duration.end
                - binding.duration.start) as usize * SCALE;

            let y = TOP_MARGIN + slot_index * ROW_HEIGHT + 4;

            // Deterministic color based on buffer ID
            let colors = [
                "#3985D6",
                "#239B78",
                "#B17AD8",
                "#D58B37",
                "#C75B65",
                "#42A5A5",
            ];

            let color = colors[
                binding.buffer_id.0 % colors.len()
            ];

            writeln!(
                svg,
                r#"<rect x="{x}" y="{y}"
                    width="{width}" height="36"
                    rx="4" fill="{color}"/>"#
            ).unwrap();

            writeln!(
                svg,
                r#"<text x="{}" y="{}"
                    fill="white" font-size="12"
                    text-anchor="middle"
                    dominant-baseline="middle">
                    B{}
                </text>"#,
                x + width / 2,
                y + 18,
                binding.buffer_id.0
            ).unwrap();
        }

        writeln!(svg, "</svg>").unwrap();

        svg
    }
}