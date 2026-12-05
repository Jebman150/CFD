use crate::{CPUBackendV0, backend::{FieldOperations, cpu::CPUStorage}};



impl FieldOperations for CPUBackendV0 {
    fn allocate<T: Default + Clone>(
        &self,
        size: usize,
    ) -> Self::Storage<T> {
        CPUStorage {
            values: vec![T::default(); size]
        }
    }

    fn allocate_with<T: Clone>(
        &self,
        size: usize,
        value: T
    ) -> Self::Storage<T> {
        CPUStorage {
            values: vec![value; size]
        }
    }

    fn upload<T: Clone>(
        &self,
        values: &[T],
    ) -> Self::Storage<T>
    {
        CPUStorage {
            values: values.to_vec()
        }
    }

    fn download<T: Clone>(
        &self,
        storage: &Self::Storage<T>,
    ) -> Vec<T>
    {
        storage.values.clone()
    }

    fn allocate_like<T: Default + Clone>(
        &self,
        other: &Self::Storage<T>,
    ) -> Self::Storage<T> {
        CPUStorage {
            values: vec![T::default(); other.get_size()]
        }
    }

    fn allocate_with_like<T: Clone>(
        &self,
        other: &Self::Storage<T>,
        value: T
    ) -> Self::Storage<T> {
        CPUStorage {
            values: vec![value; other.get_size()]
        }
    }

    fn fill<T: Clone>(
        &self,
        storage: &mut Self::Storage<T>,
        value: T,
    ) {
        storage.values.fill(value);
    }

    fn fill_func<T, Func: Fn(usize) -> T>(
        &self,
        field: &mut Self::Storage<T>,
        func: Func
    ) {
        field.values.iter_mut().enumerate().for_each(|(i, v)| *v = func(i));
    }
    
    fn copy<T: Clone>(
        &self,
        source: &Self::Storage<T>,
        destination: &mut Self::Storage<T>,
    ) {
        destination.values = source.values.clone();
    }

    fn get_size<T>(
        &self,
        storage: &Self::Storage<T>
    ) -> usize {
        storage.get_size()
    }
}