//! Compiler Targets
//!
//! Handles lowering the target-independent abstract syntax tree (_AST_) into
//! target-specific machine intermediate representation (_MIR_) and emitting
//! textual assembly.

pub mod x86_64;
