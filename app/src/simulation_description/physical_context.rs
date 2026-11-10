
/// Defining an SI Unit dimension with the following convention:
/// 
/// m     kg       s       A      K      mol cd
/// 
/// meter kilogram seconds ampere kelvin mol candela
/// 
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SIDimensions(pub [i32; 7]);
const DIMENSION_LABELS: [&'static str; 7] = ["m", "kg", "s", "A", "K", "mol", "cd"];

impl std::fmt::Display for SIDimensions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for d in 0..7 {
            let exponent = self.0[d];
            if exponent != 0 {
                write!(f, "{}^{} ", DIMENSION_LABELS[d], exponent)?;
            }
        }
        Ok(())
    }
}

impl SIDimensions {
    pub const PRESSURE: Self = Self(
        [-1, 1, -2, 0, 0, 0, 0]
    );

    pub const VELOCITY: Self = Self(
        [1, 0, -1, 0, 0, 0, 0]
    );

    pub const NO_UNIT: Self = Self(
        [0, 0, 0, 0, 0, 0, 0]
    );

    pub const LENGTH: Self = Self(
        [1, 0, 0, 0, 0, 0, 0]
    );

    pub const TIME: Self = Self(
        [0, 0, 1, 0, 0, 0, 0]
    );

    pub const DENSITY: Self = Self(
        [-3, 1, 0, 0, 0, 0, 0]
    );

    /// Divergence is computed as the
    /// spacial derivative, therefore
    /// the spacial dimension is decreased
    /// by 1:
    /// m/s => 1/s
    pub fn div(other: &Self) -> Self {
        let mut dims = other.0;
        dims[0] -= 1;
        Self (dims)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhysicalValue {
    pub value: f32,
    pub unit: SIDimensions,
}

impl PhysicalValue {
    pub fn pascal(value: f32) -> Self {
        Self {
            value,
            unit: SIDimensions::PRESSURE
        }
    }

    pub fn meter(value: f32) -> Self {
        Self {
            value,
            unit: SIDimensions::LENGTH
        }
    }

    pub fn seconds(value: f32) -> Self {
        Self {
            value,
            unit: SIDimensions::TIME
        }
    }

    pub fn density(value: f32) -> Self {
        Self {
            value,
            unit: SIDimensions::DENSITY
        }
    }

    pub fn velocity(value: f32) -> Self {
        Self {
            value,
            unit: SIDimensions::VELOCITY
        }
    }

    pub fn check_unit(&self, unit: SIDimensions) -> anyhow::Result<()> {
        if self.unit != unit {
            return Err(anyhow::Error::msg(format!("Invalid units: expected {} but got {}", unit, self.unit)));
        }
        Ok(())
    }
}