use std::collections::HashMap;
use std::ffi::{c_double, c_int, c_long, c_uint, c_ulong};
use std::fmt;

use crate::compiler::frontend::parser::semantics::resolution::{BindingInfo, BindingKey};
use crate::compiler::frontend::types::{ConstantValue, Type};

/// Static initializer of a declaration.
#[derive(Debug, Clone, Copy)]
pub enum StaticInit {
    Int(c_int),
    Long(c_long),
    UInt(c_uint),
    ULong(c_ulong),
    Double(c_double),
}

impl StaticInit {
    pub fn convert_to(self, ty: &Type) -> Self {
        match ty {
            Type::Int => Self::Int(match self {
                Self::Int(i) => i,
                Self::Long(i) => i as c_int,
                Self::UInt(i) => i.cast_signed(),
                Self::ULong(i) => i as c_int,
                Self::Double(i) => i as c_int,
            }),
            Type::Long => Self::Long(match self {
                Self::Int(i) => i.into(),
                Self::Long(i) => i,
                Self::UInt(i) => i.into(),
                Self::ULong(i) => i.cast_signed(),
                Self::Double(i) => i as c_long,
            }),
            Type::UInt => Self::UInt(match self {
                Self::Int(i) => i as c_uint,
                Self::Long(i) => i as c_uint,
                Self::UInt(i) => i,
                Self::ULong(i) => i as c_uint,
                Self::Double(i) => i as c_uint,
            }),
            Type::ULong => Self::ULong(match self {
                Self::Int(i) => i as c_ulong,
                Self::Long(i) => i as c_ulong,
                Self::UInt(i) => i.into(),
                Self::ULong(i) => i,
                Self::Double(i) => i as c_ulong,
            }),
            #[allow(clippy::cast_precision_loss)]
            Type::Double => Self::Double(match self {
                Self::Int(i) => i.into(),
                Self::Long(i) => i as c_double,
                Self::UInt(i) => i.into(),
                Self::ULong(i) => i as c_double,
                Self::Double(i) => i,
            }),
            Type::Fn { .. } => unreachable!(),
        }
    }

    pub const fn as_c_long(self) -> c_long {
        match self {
            StaticInit::Int(i) => i as c_long,
            StaticInit::Long(i) => i,
            StaticInit::UInt(i) => i as c_long,
            StaticInit::ULong(i) => i.cast_signed(),
            StaticInit::Double(i) => i.to_bits().cast_signed(),
        }
    }
}

impl From<ConstantValue> for StaticInit {
    fn from(c: ConstantValue) -> Self {
        match c {
            ConstantValue::Int(i) => StaticInit::Int(i),
            ConstantValue::Long(i) => StaticInit::Long(i),
            ConstantValue::UInt(i) => StaticInit::UInt(i),
            ConstantValue::ULong(i) => StaticInit::ULong(i),
            ConstantValue::Double(i) => StaticInit::Double(i),
        }
    }
}

impl PartialEq for StaticInit {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Int(l0), Self::Int(r0)) => l0 == r0,
            (Self::Long(l0), Self::Long(r0)) => l0 == r0,
            (Self::UInt(l0), Self::UInt(r0)) => l0 == r0,
            (Self::ULong(l0), Self::ULong(r0)) => l0 == r0,
            (Self::Double(l0), Self::Double(r0)) => l0.to_bits() == r0.to_bits(),
            _ => false,
        }
    }
}

impl Eq for StaticInit {}

impl fmt::Display for StaticInit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StaticInit::Int(i) => write!(f, "{i}"),
            StaticInit::Long(i) => write!(f, "{i}"),
            StaticInit::UInt(i) => write!(f, "{i}"),
            StaticInit::ULong(i) => write!(f, "{i}"),
            StaticInit::Double(i) => write!(f, "{}", i.to_bits()),
        }
    }
}

/// Linkage of a symbol across translation units.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Linkage {
    External,
    Internal,
}

/// Storage duration of a symbol.
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub enum StorageDuration {
    Automatic,
    Static,
}

/// Declaration state of a symbol.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SymbolState {
    Declared,
    Tentative,
    /// Fully defined without constant initializer (e.g., functions, automatic
    /// variables).
    Defined,
    /// Fully defined with constant initializer (e.g., static storage duration).
    Initialized(StaticInit),
}

impl SymbolState {
    /// Returns `true` if the symbol state represents a definition.
    pub const fn is_definition(self) -> bool {
        !matches!(self, SymbolState::Declared)
    }

    /// Returns `true` if the new state can promote (update) from the existing
    /// state.
    pub const fn is_promotable(self, new: SymbolState) -> bool {
        matches!(
            (self, new),
            (
                SymbolState::Declared,
                SymbolState::Tentative | SymbolState::Defined | SymbolState::Initialized(_),
            ) | (
                SymbolState::Tentative,
                SymbolState::Defined | SymbolState::Initialized(_)
            )
        )
    }
}

/// Information resolved for a canonical symbol.
#[derive(Debug, Clone)]
pub struct SymbolInfo {
    pub state: SymbolState,
    pub linkage: Option<Linkage>,
    pub ty: Type,
    pub duration: Option<StorageDuration>,
    /// If this symbol has been emitted to _IR_.
    pub is_emitted: bool,
}

/// Mapping of canonical identifier to symbol information.
pub type SymbolTable = HashMap<String, SymbolInfo>;

/// Converts a map of scoped symbol bindings into a map of canonical symbols
/// and their associated resolved information.
pub fn convert_bindings_map<S: std::hash::BuildHasher>(
    binding_map: HashMap<BindingKey, BindingInfo, S>,
) -> SymbolTable {
    let mut table = SymbolTable::new();

    for info in binding_map.into_values() {
        table
            .entry(info.canonical)
            // Merge entries rather than overwriting them, since the same
            // symbol may be declared in multiple scopes and iteration order is
            // non-deterministic.
            .and_modify(|existing| {
                // Preserve existing definitions over declarations.
                if !existing.state.is_definition() {
                    existing.state = info.state;
                }

                existing.linkage = existing.linkage.or(info.linkage);
            })
            .or_insert_with(|| SymbolInfo {
                state: info.state,
                linkage: info.linkage,
                ty: info.ty,
                duration: info.duration,
                is_emitted: false,
            });
    }

    table
}
