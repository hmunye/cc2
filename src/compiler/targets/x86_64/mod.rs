//! Compiler Backend (x86-64, System V ABI)
//!
//! Handles lowering the target-independent abstract syntax tree (_AST_) into
//! x86-64 machine intermediate representation (_MIR_) and emitting x86-64
//! textual assembly.

pub mod asm;
pub mod mir;

pub use mir::{Function, Instruction, MIR, Operand, Reg, generate_mir};
