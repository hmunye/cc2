//! Compiler Frontend
//!
//! Handles transforming a _C_ translation unit into a structured, semantically
//! valid, abstract syntax tree (_AST_).

pub mod lexer;
pub mod parser;
pub mod types;

pub use lexer::Lexer;
pub use parser::ast::{self, parse_ast};
