
pub struct Dim<const D: usize>;

pub trait Space {
    type Dimension;
    const D: usize;
    fn print() -> String;
}

pub struct R<const D: usize>;

impl<const D: usize> Space for R<D> {
    type Dimension = Dim<D>;
    const D: usize = D;
    
    fn print() -> String {
        format!("R{}", D)
    }
    
}

pub type R1 = R<1>;
pub type R2 = R<2>;
pub type R3 = R<3>;