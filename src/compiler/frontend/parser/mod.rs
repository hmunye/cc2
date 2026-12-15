//! Syntax and Semantics
//!
//! Compiler passes responsible for building and analyzing a _C_ translation
//! unit's abstract representation.

pub mod ast;
pub mod semantics;

pub use semantics::SymbolTable;
