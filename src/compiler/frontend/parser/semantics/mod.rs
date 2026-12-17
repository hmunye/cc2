//! Semantic Analysis
//!
//! Compiler passes that verify the semantic correctness of an abstract syntax
//! tree (_AST_).

pub mod control_flow;
pub mod labels;
pub mod resolution;
pub mod scope;
pub mod switch;
pub mod symbol_table;
pub mod typeck;

pub use control_flow::ctrl_resolution;
pub use labels::label_resolution;
pub use resolution::symbol_resolution;
pub use scope::Scope;
pub use switch::switch_resolution;
pub use symbol_table::{
    Linkage, StaticInit, StorageDuration, SymbolInfo, SymbolState, SymbolTable,
    convert_bindings_map,
};
pub use typeck::type_resolution;
