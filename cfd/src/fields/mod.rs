use std::marker::PhantomData;

use math::{Dim, Field, Space, TensorValue};

use crate::{backend::Backend, boundary_conditions::BoundaryConditions};

pub enum LocationMarker {
    Cell,
    Face,
    Point,
}
pub trait Location {
    const MARKER: LocationMarker;   
}
pub struct CellLocation;
impl Location for CellLocation {
    const MARKER: LocationMarker = LocationMarker::Cell;
}
pub struct FaceLocation;
impl Location for FaceLocation {
    const MARKER: LocationMarker = LocationMarker::Face;
}
pub struct PointLocation;
impl Location for PointLocation {
    const MARKER: LocationMarker = LocationMarker::Point;
}

pub struct FieldInstance<B, S, T, SID, const D: usize, A = CellLocation>
where
    B: Backend,
    S: Space<Dimension = Dim<D>>,
    T: TensorValue,
{
    pub field: Field<S, T, SID>,
    pub storage: B::Storage<T::Storage>,
    pub boundary_conditions: BoundaryConditions<D, T::Storage>,
    _location: PhantomData<A>,
}

impl<B, S, T, SID, const D: usize, A> FieldInstance<B, S, T, SID, D, A>
where
    B: Backend,
    S: Space<Dimension = Dim<D>>,
    T: TensorValue,
    A: Location
{
    pub fn new(field: Field<S, T, SID>, storage: B::Storage<T::Storage>) -> Self {
        Self {
            field,
            storage,
            boundary_conditions: BoundaryConditions::none(),
            _location: PhantomData
        }
    }
}