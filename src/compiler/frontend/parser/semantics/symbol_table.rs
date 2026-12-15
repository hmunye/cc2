use std::collections::HashMap;

use crate::compiler::frontend::parser::semantics::resolution::{BindingInfo, BindingKey};
use crate::compiler::frontend::types::Type;

/// Information resolved for a canonical symbol.
#[derive(Debug, Clone)]
pub struct SymbolInfo {
    pub ty: Type,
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
        table.insert(info.canonical, SymbolInfo { ty: info.ty });
    }

    table
}
