#[macro_export]
macro_rules! global_id {
    ($name:ident) => {
        paste::paste! {
            static [<$name:upper>]: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

            #[derive(Debug, PartialEq, Eq, Clone, Copy, Hash)]
            pub struct $name(pub usize);

            impl $name {
                pub fn new() -> Self {
                    Self([<$name:upper>].fetch_add(1, std::sync::atomic::Ordering::Relaxed) as usize)
                }
            }
        }
    };
}