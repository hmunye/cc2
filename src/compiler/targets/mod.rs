//! Compiler Targets
//!
//! Handles lowering the target-agnostic intermediate representation (_IR_) into
//! target-specific machine intermediate representation (_MIR_) and emitting
//! textual assembly.

pub mod x86_64;
