//! Machine Intermediate Representation (x86-64)
//!
//! Compiler pass that lowers an abstract syntax tree (_AST_) into x86-64
//! machine intermediate representation.

use std::ffi::c_int;
use std::fmt;

use crate::compiler::frontend::ast::{self, AST};
use crate::compiler::frontend::types;

/// x86-64 Machine Intermediate Representation (_MIR_).
#[derive(Debug)]
pub struct MIR<'a> {
    pub program: Function<'a>,
}

impl fmt::Display for MIR<'_> {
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

/// Generate x86-64 machine intermediate representation (_MIR_) from an abstract
/// syntax tree (_AST_).
#[must_use]
pub fn generate_mir<'a>(ast: &'a AST<'_>) -> MIR<'a> {
    MIR {
        program: generate_mir_function(&ast.program),
    }
}

/// Generate a x86-64 _MIR_ function from an _AST_ function.
fn generate_mir_function<'a>(f: &'a ast::Function<'_>) -> Function<'a> {
    let mut instructions = Vec::new();

    match &f.body {
        ast::Statement::Return(expr) => {
            let src = generate_mir_operand(expr);

            instructions.extend([
                Instruction::Mov {
                    src,
                    dst: Operand::Register(Reg::AX),
                },
                Instruction::Ret,
            ]);
        }
    }

    Function {
        label: &f.ident.0,
        instructions,
    }
}

/// Generate a x86-64 _MIR_ operand from an _AST_ expression.
const fn generate_mir_operand(expr: &ast::Expression) -> Operand {
    match expr {
        ast::Expression::Constant(v) => match v {
            types::ConstantValue::Int(i) => Operand::Imm32(*i),
        },
        ast::Expression::Unary { .. } => todo!(),
    }
}
