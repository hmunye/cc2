//! Machine Intermediate Representation (x86-64)
//!
//! Compiler pass that lowers an intermediate representation (_IR_) into x86-64
//! machine intermediate representation.

use std::ffi::c_int;
use std::fmt;

use crate::compiler::frontend::types;
use crate::compiler::ir::{self, IR};

/// x86-64 Machine Intermediate Representation (_MIR_).
#[derive(Debug)]
pub struct MIRx86<'a> {
    pub program: Function<'a>,
}

impl fmt::Display for MIRx86<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Program")?;
        writeln!(f, "{:4}{}", "", self.program)
    }
}

/// x86-64 _MIR_ function.
#[derive(Debug)]
pub struct Function<'a> {
    pub label: &'a str,
    pub instructions: Vec<Instruction>,
}

impl fmt::Display for Function<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Label {:?}:", self.label)?;

        for inst in &self.instructions {
            writeln!(f, "{:8}{inst}", "")?;
        }

        Ok(())
    }
}

/// x86-64 _MIR_ instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Instruction {
    Mov { src: Operand, dst: Operand },
    Ret,
}

impl fmt::Display for Instruction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Instruction::Mov { src, dst } => {
                let src_str = format!("{src}");
                let len = src_str.len();

                let max_width: usize = 32;
                let width = max_width.saturating_sub(len);

                write!(
                    f,
                    "{:<15}{src_str} {:>width$}  {dst}",
                    "Mov",
                    "->",
                    width = width
                )
            }
            Instruction::Ret => write!(f, "Ret"),
        }
    }
}

/// x86-64 _MIR_ operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Operand {
    Imm32(c_int),
    Register(Reg),
}

impl fmt::Display for Operand {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Operand::Imm32(i) => write!(f, "{i}"),
            Operand::Register(r) => write!(f, "%{r:?}"),
        }
    }
}

/// x86-64 _MIR_ register.
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub enum Reg {
    /// `%rax` (64-bit), `%eax` (32-bit), `%ax` (16-bit), `%al` (8-bit low),
    /// `%ah` (8-bit high).
    AX,
}

/// Generates x86-64 machine intermediate representation (_MIR_) from an
/// intermediate representation (_IR_).
#[must_use]
pub fn generate_mir<'a>(ir: &'a IR<'_>) -> MIRx86<'a> {
    MIRx86 {
        program: generate_mir_function(&ir.program),
    }
}

/// Generates a x86-64 _MIR_ function from an _IR_ function.
fn generate_mir_function<'a>(f: &'a ir::Function<'_>) -> Function<'a> {
    let mut instructions = Vec::new();

    for inst in &f.body {
        match inst {
            ir::Instruction::Return(v) => {
                let src = generate_mir_operand(v);

                instructions.extend([
                    Instruction::Mov {
                        src,
                        dst: Operand::Register(Reg::AX),
                    },
                    Instruction::Ret,
                ]);
            }
            ir::Instruction::Unary { .. } => todo!(),
        }
    }

    Function {
        label: f.ident,
        instructions,
    }
}

/// Generates a x86-64 _MIR_ operand from an _IR_ value.
const fn generate_mir_operand(val: &ir::Value<'_>) -> Operand {
    match val {
        ir::Value::Constant(v) => match v {
            types::ConstantValue::Int(i) => Operand::Imm32(*i),
        },
        ir::Value::Var { .. } => todo!(),
    }
}
