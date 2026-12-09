//! Semantic Analysis
//!
//! Compiler passes that verify the semantic correctness of an abstract syntax
//! tree (_AST_).

pub mod resolution;
pub mod scope;

pub use resolution::symbol_resolution;
pub use scope::Scope;
