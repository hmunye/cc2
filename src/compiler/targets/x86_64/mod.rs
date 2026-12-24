//! Compiler Backend (x86-64, System V ABI)
//!
//! Handles lowering the target-agnostic intermediate representation (_IR_) into
//! x86-64 machine intermediate representation (_MIR_) and emitting x86-64
//! textual assembly.

pub mod asm;
pub mod mir;

pub use mir::{
    BinaryOperator, Function, Instruction, Item, MIRx86, Operand, Reg, Size, UnaryOperator,
    generate_mir,
};
