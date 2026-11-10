

pub mod staggered_grid;

#[derive(Debug, Hash, PartialEq, Eq, Clone, Copy)]
pub struct SpaceID(pub usize);

#[derive(Debug, Hash, PartialEq, Eq, Clone, Copy)]
pub struct FieldID(pub usize);

#[derive(Debug, Hash, PartialEq, Eq, Clone, Copy)]
pub struct OperatorID(pub usize);

#[derive(Debug)]
pub struct DiscretizationIR {
    pub spaces: Vec<SpaceDefinition>,
    pub fields: Vec<FieldDefinition>,
    pub operators: Vec<OperatorDefinition>,
}

#[derive(Debug)]
pub struct OperatorDefinition {
    pub id: OperatorID,
    pub kind: OperatorKind,
    pub input: Vec<SpaceID>,
    pub output: Vec<SpaceID>,
}

#[derive(Debug)]
pub enum OperatorKind {
    Divergence,
    Gradient,
    Laplacian,
}

#[derive(Debug)]
pub struct FieldDefinition {
    pub id: FieldID,
    pub name: String,
    pub components: Vec<SpaceID>,
}

#[derive(Debug)]
pub struct SpaceDefinition {
    pub id: SpaceID,
    pub location: SampleLocation,
    pub resolution: Vec<usize>,
}

#[derive(Debug)]
pub enum SampleLocation {
    CellCenter,
    Face { axis: usize },
}

impl DiscretizationIR {
    pub fn log(&self) {
        tracing::info!("Interpreted discretization scheme:");
        tracing::info!("Spaces:");
        for s in self.spaces.iter() {
            tracing::info!(" - ID({}): Location {:?}, resolution {:?}", s.id.0, s.location, s.resolution);
        }
        tracing::info!("Fields:");
        for f in self.fields.iter() {
            tracing::info!(" - ID({}): Name {}, components of space {:?}", f.id.0, f.name, f.components.iter().map(|id| id.0).collect::<Vec<usize>>());
        }
        tracing::info!("Operators:");
        for op in self.operators.iter() {
            tracing::info!(" - ID({}): {:?}, operating on spaces {:?} and outputting space {:?}",
                op.id.0,
                op.kind,
                op.input.iter().map(|id| id.0).collect::<Vec<usize>>(),
                op.output.iter().map(|id| id.0).collect::<Vec<usize>>()
            );
        }
        tracing::info!("END OF DISCRETIZATION SCHEME");
    }
}