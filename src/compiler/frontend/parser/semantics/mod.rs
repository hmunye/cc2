//! Semantic Analysis
//!
//! Compiler passes that verify the semantic correctness of an abstract syntax
//! tree (_AST_).

pub mod control_flow;
pub mod labels;
pub mod resolution;
pub mod scope;

pub use control_flow::ctrl_resolution;
pub use labels::label_resolution;
pub use resolution::symbol_resolution;
pub use scope::Scope;
