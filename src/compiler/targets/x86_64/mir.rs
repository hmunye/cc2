//! Machine Intermediate Representation (x86-64)
//!
//! Compiler pass that lowers an intermediate representation (_IR_) into x86-64
//! machine intermediate representation.

use std::borrow::Borrow;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::ffi::c_int;
use std::fmt;

use crate::compiler::frontend::{ast, types};
use crate::compiler::ir::{self, IR};

/// x86-64 Machine Intermediate Representation (_MIR_).
#[derive(Debug)]
pub struct MIRx86<'a> {
    pub program: Vec<Function<'a>>,
}

impl fmt::Display for MIRx86<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Program")?;

        for func in &self.program {
            writeln!(f, "{:4}{func}", "")?;
        }

        Ok(())
    }
}

/// x86-64 _MIR_ function.
#[derive(Debug)]
pub struct Function<'a> {
    pub label: &'a str,
    pub instructions: Vec<Instruction<'a>>,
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
pub enum Instruction<'a> {
    Mov {
        src: Operand<'a>,
        dst: Operand<'a>,
    },
    Unary {
        op: UnaryOperator,
        dst: Operand<'a>,
    },
    Binary {
        op: BinaryOperator,
        rhs: Operand<'a>,
        dst: Operand<'a>,
    },
    Cmp {
        rhs: Operand<'a>,
        lhs: Operand<'a>,
    },
    Idiv(Operand<'a>),
    Cdq,
    Jmp(&'a str),
    JmpC {
        code: CondCode,
        target: &'a str,
    },
    SetC {
        code: CondCode,
        dst: Operand<'a>,
    },
    Label(&'a str),
    StackAllocate(isize),
    Ret,
}

impl fmt::Display for Instruction<'_> {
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
            Instruction::Unary { op, dst } => write!(f, "{:<15}{dst}", format!("{op:?}")),
            Instruction::Binary { op, rhs, dst } => {
                let rhs_str = format!("{rhs}");
                let len = rhs_str.len();

                let max_width: usize = 33;
                let width = max_width.saturating_sub(len);

                write!(
                    f,
                    "{:<15}{rhs_str} {:<width$} {dst}",
                    format!("{op:?}"),
                    "",
                    width = width
                )
            }
            Instruction::Cmp { rhs, lhs } => {
                let rhs_str = format!("{rhs}");
                let len = rhs_str.len();

                let max_width: usize = 32;
                let width = max_width.saturating_sub(len);

                write!(
                    f,
                    "{:<15}{rhs_str} {:>width$}  {lhs}",
                    "Cmp",
                    "->",
                    width = width
                )
            }
            Instruction::Idiv(div) => write!(f, "{:<15}{div}", "Idiv"),
            Instruction::Cdq => write!(f, "Cdq"),
            Instruction::Jmp(target) => write!(f, "{:<15}{target:?}", "Jmp"),
            Instruction::JmpC { code, target } => {
                write!(f, "{:<15}{target:?}", format!("Jmp{code:?}"))
            }
            Instruction::SetC { code, dst } => write!(f, "{:<15}{dst}", format!("Set{code:?}")),
            Instruction::Label(label) => write!(f, "{:<15}{label:?}", "Label"),
            Instruction::StackAllocate(i) => write!(f, "{:<15}{i}", "StackAllocate"),
            Instruction::Ret => write!(f, "Ret"),
        }
    }
}

/// x86-64 _MIR_ operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Operand<'a> {
    Imm32(c_int),
    Register(Reg),
    Symbol { ident: &'a str },
    Stack(isize),
}

impl Operand<'_> {
    /// Returns `true` if the operand refers to a memory location.
    pub const fn is_memory_operand(&self) -> bool {
        matches!(self, Operand::Stack(_))
    }
}

impl fmt::Display for Operand<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Operand::Imm32(i) => write!(f, "{i}"),
            Operand::Register(r) => write!(f, "%{r:?}"),
            Operand::Symbol { ident } => write!(f, "{ident:?}"),
            Operand::Stack(i) => write!(f, "stack({i})"),
        }
    }
}

/// x86-64 _MIR_ register.
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub enum Reg {
    /// `%rax` (64-bit), `%eax` (32-bit), `%ax` (16-bit), `%al` (8-bit low),
    /// `%ah` (8-bit high).
    AX,
    /// `%rcx` (64-bit), `%ecx` (32-bit), `%cx` (16-bit), `%cl` (8-bit low),
    /// `%ch` (8-bit high).
    CX,
    /// `%rdx` (64-bit), `%edx` (32-bit), `%dx` (16-bit), `%dl` (8-bit low),
    /// `%dh` (8-bit high).
    DX,
    /// `%r10` (64-bit), `%r10d` (32-bit), `%r10w` (16-bit), `%r10b`
    /// (8-bit low).
    R10,
    /// `%r11` (64-bit), `%r11d` (32-bit), `%r11w` (16-bit), `%r11b`
    /// (8-bit low).
    R11,
}

/// x86-64 _MIR_ conditional code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CondCode {
    E,
    NE,
    G,
    GE,
    L,
    LE,
}

impl fmt::Display for CondCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CondCode::E => write!(f, "e"),
            CondCode::NE => write!(f, "ne"),
            CondCode::G => write!(f, "g"),
            CondCode::GE => write!(f, "ge"),
            CondCode::L => write!(f, "l"),
            CondCode::LE => write!(f, "le"),
        }
    }
}

/// x86-64 _MIR_ unary operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOperator {
    Neg,
    Not,
}

/// x86-64 _MIR_ binary operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOperator {
    Add,
    Sub,
    Imul,
    And,
    Or,
    Xor,
    Shl,
    /// Right-shift (logical).
    #[allow(unused)]
    Shr,
    /// Right-shift (arithmetic).
    Sar,
}

/// Generates x86-64 machine intermediate representation (_MIR_) from an
/// intermediate representation (_IR_).
#[must_use]
pub fn generate_mir<'a>(ir: &'a IR<'_>) -> MIRx86<'a> {
    let mut program = Vec::with_capacity(ir.program.len());

    for f in &ir.program {
        program.push(generate_mir_function(f));
    }

    let mut mir = MIRx86 { program };

    for f in &mut mir.program {
        let instructions = &mut f.instructions;

        let stack_size = resolve_symbols(instructions);

        legalize_instructions(instructions);

        if stack_size > 0 {
            // NOTE: O(n) time complexity.
            instructions.insert(0, Instruction::StackAllocate(stack_size));
        }
    }

    mir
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
            ir::Instruction::Unary { op, src, dst } => {
                let dst = generate_mir_operand(dst);

                if matches!(op, ast::UnaryOperator::Not) {
                    instructions.extend([
                        Instruction::Cmp {
                            rhs: Operand::Imm32(0),
                            lhs: generate_mir_operand(src),
                        },
                        Instruction::Mov {
                            src: Operand::Imm32(0),
                            dst,
                        },
                        Instruction::SetC {
                            code: CondCode::E,
                            dst,
                        },
                    ]);
                } else {
                    let op = match op {
                        ast::UnaryOperator::Complement => UnaryOperator::Not,
                        ast::UnaryOperator::Negate => UnaryOperator::Neg,
                        _ => unreachable!(
                            "increment/decrement should already be lowered to an add/sub instruction"
                        ),
                    };

                    instructions.extend([
                        Instruction::Mov {
                            src: generate_mir_operand(src),
                            dst,
                        },
                        Instruction::Unary { op, dst },
                    ]);
                }
            }
            ir::Instruction::Binary { op, lhs, rhs, dst } => {
                let dst = generate_mir_operand(dst);

                match op {
                    ast::BinaryOperator::Divide | ast::BinaryOperator::Modulo => {
                        let src = if matches!(op, ast::BinaryOperator::Divide) {
                            // Quotient placed in `%eax`.
                            Operand::Register(Reg::AX)
                        } else {
                            // Remainder placed in `%edx`.
                            Operand::Register(Reg::DX)
                        };

                        instructions.extend([
                            Instruction::Mov {
                                src: generate_mir_operand(lhs),
                                dst: Operand::Register(Reg::AX),
                            },
                            Instruction::Cdq,
                            Instruction::Idiv(generate_mir_operand(rhs)),
                            Instruction::Mov { src, dst },
                        ]);
                    }
                    ast::BinaryOperator::OrdGreater
                    | ast::BinaryOperator::OrdLess
                    | ast::BinaryOperator::OrdLessEq
                    | ast::BinaryOperator::OrdGreaterEq
                    | ast::BinaryOperator::Eq
                    | ast::BinaryOperator::NotEq => {
                        let cc = match op {
                            ast::BinaryOperator::OrdGreater => CondCode::G,
                            ast::BinaryOperator::OrdLess => CondCode::L,
                            ast::BinaryOperator::OrdLessEq => CondCode::LE,
                            ast::BinaryOperator::OrdGreaterEq => CondCode::GE,
                            ast::BinaryOperator::Eq => CondCode::E,
                            ast::BinaryOperator::NotEq => CondCode::NE,
                            _ => unreachable!(
                                "non-relational/equality binary operators should not reach this match arm"
                            ),
                        };

                        instructions.extend([
                            Instruction::Cmp {
                                rhs: generate_mir_operand(rhs),
                                lhs: generate_mir_operand(lhs),
                            },
                            Instruction::Mov {
                                src: Operand::Imm32(0),
                                dst,
                            },
                            Instruction::SetC { code: cc, dst },
                        ]);
                    }
                    _ => {
                        let op = ast_to_mir_binop(*op).unwrap_or_else(|| {
                            panic!(
                                "ast::BinaryOperator '{op:?}' could not be converted to mir::BinaryOperator"
                            );
                        });

                        instructions.extend([
                            Instruction::Mov {
                                src: generate_mir_operand(lhs),
                                dst,
                            },
                            Instruction::Binary {
                                op,
                                rhs: generate_mir_operand(rhs),
                                dst,
                            },
                        ]);
                    }
                }
            }
            ir::Instruction::Copy { src, dst } => {
                instructions.push(Instruction::Mov {
                    src: generate_mir_operand(src),
                    dst: generate_mir_operand(dst),
                });
            }
            ir::Instruction::Jump(label) => {
                instructions.push(Instruction::Jmp(label.as_str()));
            }
            ir::Instruction::JumpIfZero { cond, target }
            | ir::Instruction::JumpIfNotZero { cond, target } => {
                let code = if let ir::Instruction::JumpIfZero { .. } = inst {
                    CondCode::E
                } else {
                    CondCode::NE
                };

                instructions.extend([
                    Instruction::Cmp {
                        rhs: Operand::Imm32(0),
                        lhs: generate_mir_operand(cond),
                    },
                    Instruction::JmpC {
                        code,
                        target: target.as_str(),
                    },
                ]);
            }
            ir::Instruction::Label(label) => {
                instructions.push(Instruction::Label(label.as_str()));
            }
            ir::Instruction::FnCall { .. } => todo!(),
        }
    }

    Function {
        label: f.ident,
        instructions,
    }
}

/// Generates a x86-64 _MIR_ operand from an _IR_ value.
fn generate_mir_operand<'a>(val: &'a ir::Value<'_>) -> Operand<'a> {
    match val {
        ir::Value::Constant(v) => match v {
            types::ConstantValue::Int(i) => Operand::Imm32(*i),
        },
        ir::Value::Var { ident } => Operand::Symbol {
            ident: ident.borrow(),
        },
    }
}

/// Resolves symbolic operands in x86-64 _MIR_ instructions with their
/// corresponding locations in the virtual address space, returning the total
/// stack space allocated.
fn resolve_symbols(instructions: &mut Vec<Instruction<'_>>) -> isize {
    let mut offsets: HashMap<&str, isize> = HashMap::default();
    let mut stack_size = 0;

    let mut resolve_symbol = |ident| {
        let offset = match offsets.entry(ident) {
            Entry::Occupied(entry) => *entry.get(),
            Entry::Vacant(entry) => {
                // NOTE: Currently assuming 4-byte offsets.
                stack_size += 4;
                entry.insert(-stack_size);
                -stack_size
            }
        };

        Operand::Stack(offset)
    };

    for inst in instructions {
        match inst {
            Instruction::Mov { src, dst } => {
                if let Operand::Symbol { ident } = src {
                    *src = resolve_symbol(ident);
                }

                if let Operand::Symbol { ident } = dst {
                    *dst = resolve_symbol(ident);
                }
            }
            Instruction::Unary { dst, .. } | Instruction::SetC { dst, .. } => {
                if let Operand::Symbol { ident } = dst {
                    *dst = resolve_symbol(ident);
                }
            }
            Instruction::Binary { rhs, dst, .. } => {
                if let Operand::Symbol { ident } = rhs {
                    *rhs = resolve_symbol(ident);
                }

                if let Operand::Symbol { ident } = dst {
                    *dst = resolve_symbol(ident);
                }
            }
            Instruction::Cmp { rhs, lhs } => {
                if let Operand::Symbol { ident, .. } = rhs {
                    *rhs = resolve_symbol(ident);
                }

                if let Operand::Symbol { ident, .. } = lhs {
                    *lhs = resolve_symbol(ident);
                }
            }
            Instruction::Idiv(div) => {
                if let Operand::Symbol { ident } = div {
                    *div = resolve_symbol(ident);
                }
            }
            _ => {}
        }
    }

    stack_size
}

/// Rewrites x86-64 _MIR_ instructions with invalid operands into valid x86-64
/// instruction forms.
fn legalize_instructions(instructions: &mut Vec<Instruction<'_>>) {
    let mut i = 0;

    while i < instructions.len() {
        let inst = &mut instructions[i];

        match inst {
            Instruction::Mov { src, dst } if src.is_memory_operand() && dst.is_memory_operand() => {
                let src = *src;
                let dst = *dst;

                instructions.splice(
                    i..=i,
                    [
                        Instruction::Mov {
                            src,
                            dst: Operand::Register(Reg::R10),
                        },
                        Instruction::Mov {
                            src: Operand::Register(Reg::R10),
                            dst,
                        },
                    ],
                );

                // Ensures the two new instructions are skipped.
                i += 1;
            }
            Instruction::Idiv(div) if matches!(div, Operand::Imm32(_)) => {
                let div = *div;

                instructions.splice(
                    i..=i,
                    [
                        Instruction::Mov {
                            src: div,
                            dst: Operand::Register(Reg::R10),
                        },
                        Instruction::Idiv(Operand::Register(Reg::R10)),
                    ],
                );

                // Ensures the two new instructions are skipped.
                i += 1;
            }
            Instruction::Binary { op, rhs, dst }
                if matches!(
                    op,
                    BinaryOperator::Add
                        | BinaryOperator::Sub
                        | BinaryOperator::And
                        | BinaryOperator::Or
                        | BinaryOperator::Xor
                ) && rhs.is_memory_operand()
                    && dst.is_memory_operand() =>
            {
                let rhs = *rhs;
                let dst = *dst;
                let op = *op;

                instructions.splice(
                    i..=i,
                    [
                        Instruction::Mov {
                            src: rhs,
                            dst: Operand::Register(Reg::R10),
                        },
                        Instruction::Binary {
                            op,
                            rhs: Operand::Register(Reg::R10),
                            dst,
                        },
                    ],
                );

                // Ensures the two new instructions are skipped.
                i += 1;
            }
            Instruction::Binary {
                op: BinaryOperator::Imul,
                rhs,
                dst,
            } if dst.is_memory_operand() => {
                let rhs = *rhs;
                let dst = *dst;

                instructions.splice(
                    i..=i,
                    [
                        Instruction::Mov {
                            src: dst,
                            dst: Operand::Register(Reg::R11),
                        },
                        Instruction::Binary {
                            op: BinaryOperator::Imul,
                            rhs,
                            dst: Operand::Register(Reg::R11),
                        },
                        Instruction::Mov {
                            src: Operand::Register(Reg::R11),
                            dst,
                        },
                    ],
                );

                // Ensures the three new instructions are skipped.
                i += 2;
            }
            Instruction::Binary { op, rhs, dst }
                if matches!(
                    op,
                    BinaryOperator::Shl | BinaryOperator::Shr | BinaryOperator::Sar
                ) && !matches!(rhs, Operand::Imm32(_) | Operand::Register(Reg::CX)) =>
            {
                let rhs = *rhs;
                let dst = *dst;
                let op = *op;

                instructions.splice(
                    i..=i,
                    [
                        Instruction::Mov {
                            src: rhs,
                            dst: Operand::Register(Reg::CX),
                        },
                        Instruction::Binary {
                            op,
                            rhs: Operand::Register(Reg::CX),
                            dst,
                        },
                    ],
                );

                // Ensures the two new instructions are skipped.
                i += 1;
            }
            Instruction::Cmp { rhs, lhs }
                if (rhs.is_memory_operand() && lhs.is_memory_operand())
                    || matches!(lhs, Operand::Imm32(_)) =>
            {
                let rhs = *rhs;
                let lhs = *lhs;

                if let Operand::Imm32(_) = lhs {
                    instructions.splice(
                        i..=i,
                        [
                            Instruction::Mov {
                                src: lhs,
                                dst: Operand::Register(Reg::R11),
                            },
                            Instruction::Cmp {
                                rhs,
                                lhs: Operand::Register(Reg::R11),
                            },
                        ],
                    );
                } else {
                    instructions.splice(
                        i..=i,
                        [
                            Instruction::Mov {
                                src: rhs,
                                dst: Operand::Register(Reg::R10),
                            },
                            Instruction::Cmp {
                                rhs: Operand::Register(Reg::R10),
                                lhs,
                            },
                        ],
                    );
                }

                // Ensures the two new instructions are skipped.
                i += 1;
            }
            _ => {}
        }

        i += 1;
    }
}

/// Converts an _AST_ binary operator to it's x86-64 _MIR_ equivalent, returning
/// `None` if no equivalent exists.
const fn ast_to_mir_binop(op: ast::BinaryOperator) -> Option<BinaryOperator> {
    match op {
        ast::BinaryOperator::Add => Some(BinaryOperator::Add),
        ast::BinaryOperator::Subtract => Some(BinaryOperator::Sub),
        ast::BinaryOperator::Multiply => Some(BinaryOperator::Imul),
        ast::BinaryOperator::BitAnd => Some(BinaryOperator::And),
        ast::BinaryOperator::BitOr => Some(BinaryOperator::Or),
        ast::BinaryOperator::BitXor => Some(BinaryOperator::Xor),
        ast::BinaryOperator::ShiftLeft => Some(BinaryOperator::Shl),
        // NOTE: Currently assumes all right shifts are arithmetic.
        ast::BinaryOperator::ShiftRight => Some(BinaryOperator::Sar),
        _ => None,
    }
}
