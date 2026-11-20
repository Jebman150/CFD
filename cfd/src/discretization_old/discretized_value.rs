pub struct BufferStorageLayout {
    pub buffers: Vec<DiscretizedBuffer>,
}

#[derive(Debug)]
pub struct DiscretizedBuffer {
    pub buffer_id: BufferID,

    pub layout: BufferLayout
}

#[derive(Debug)]
pub struct BufferMetadata {
    pub location: FieldLocation,
    pub shape: [usize; 2],
    pub strides: [usize; 2]
}