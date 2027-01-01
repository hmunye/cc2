//! Machine Intermediate Representation (x86-64)
//!
//! Compiler pass that lowers an intermediate representation (_IR_) into x86-64
//! machine intermediate representation.

use std::borrow::{Borrow, Cow};
use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::ffi::{c_double, c_int};
use std::fmt;

use crate::compiler::frontend::parser::SymbolTable;
use crate::compiler::frontend::parser::semantics::{StaticInit, StorageDuration};
use crate::compiler::frontend::types::Type;
use crate::compiler::frontend::{ast, types};
use crate::compiler::ir::{self, IR};

/// x86-64 Machine Intermediate Representation (_MIR_).
#[derive(Debug)]
pub struct MIRx86<'a> {
    pub program: Vec<Item<'a>>,
    /// Functions defined within the translation unit (internal).
    pub fn_locals: HashSet<&'a str>,
}

impl fmt::Display for MIRx86<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Program")?;

        for item in &self.program {
            writeln!(f, "{:4}{item}", "")?;
        }

        Ok(())
    }
}

/// x86-64 _MIR_ top-level construct.
#[derive(Debug)]
pub enum Item<'a> {
    Fn(Function<'a>),
    Static {
        label: Cow<'a, str>,
        align: i32,
        init: StaticInit,
        is_global: bool,
        is_const: bool,
    },
}

impl fmt::Display for Item<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Item::Fn(func) => write!(f, "{func}"),
            Item::Static {
                label,
                init,
                is_global,
                ..
            } => writeln!(
                f,
                "Static ({}) {label:?} = {init}",
                if *is_global { "G" } else { "L" }
            ),
        }
    }
}

/// x86-64 _MIR_ function.
#[derive(Debug)]
pub struct Function<'a> {
    pub label: &'a str,
    pub instructions: Vec<Instruction<'a>>,
    pub is_global: bool,
}

impl fmt::Display for Function<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "Label ({}) {:?}:",
            if self.is_global { "G" } else { "L" },
            self.label
        )?;

        for inst in &self.instructions {
            writeln!(f, "{:8}{inst}", "")?;
        }

        Ok(())
    }
}

/// x86-64 assembly operand sizes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Size {
    /// 32-bit operand size.
    Longword,
    /// 64-bit operand size.
    Quadword,
    /// Double-precision floating-point operand size.
    Double,
}

/// x86-64 _MIR_ instruction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Instruction<'a> {
    Mov {
        sz: Size,
        src: Operand<'a>,
        dst: Operand<'a>,
    },
    MovSx {
        src: Operand<'a>,
        dst: Operand<'a>,
    },
    MovZx {
        src: Operand<'a>,
        dst: Operand<'a>,
    },
    Cvttsd2si {
        sz: Size,
        src: Operand<'a>,
        dst: Operand<'a>,
    },
    Cvtsi2sd {
        sz: Size,
        src: Operand<'a>,
        dst: Operand<'a>,
    },
    Unary {
        sz: Size,
        op: UnaryOperator,
        dst: Operand<'a>,
    },
    Binary {
        sz: Size,
        op: BinaryOperator,
        rhs: Operand<'a>,
        dst: Operand<'a>,
    },
    Cmp {
        sz: Size,
        rhs: Operand<'a>,
        lhs: Operand<'a>,
    },
    Idiv {
        sz: Size,
        divisor: Operand<'a>,
    },
    Div {
        sz: Size,
        divisor: Operand<'a>,
    },
    Cdq(Size),
    Jmp(Cow<'a, str>),
    JmpC {
        code: CondCode,
        target: Cow<'a, str>,
    },
    SetC {
        code: CondCode,
        dst: Operand<'a>,
    },
    Label(Cow<'a, str>),
    Push(Operand<'a>),
    Call(&'a str),
    Ret,
}

impl fmt::Display for Instruction<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Instruction::Mov { src, dst, .. }
            | Instruction::MovSx { src, dst }
            | Instruction::MovZx { src, dst }
            | Instruction::Cvttsd2si { src, dst, .. }
            | Instruction::Cvtsi2sd { src, dst, .. } => {
                let src_str = format!("{src}");
                let len = src_str.len();

                let max_width: usize = 32;
                let width = max_width.saturating_sub(len);

                let inst = match self {
                    Instruction::Mov { .. } => "Mov",
                    Instruction::MovSx { .. } => "MovSx",
                    Instruction::MovZx { .. } => "MovZx",
                    Instruction::Cvttsd2si { .. } => "Cvttsd2si",
                    Instruction::Cvtsi2sd { .. } => "Cvtsi2sd",
                    _ => unreachable!(),
                };

                write!(
                    f,
                    "{:<15}{src_str} {:>width$}  {dst}",
                    inst,
                    "->",
                    width = width
                )
            }
            Instruction::Unary { op, dst, .. } => write!(f, "{:<15}{dst}", format!("{op:?}")),
            Instruction::Binary { op, rhs, dst, .. } => {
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
            Instruction::Cmp { rhs, lhs, .. } => {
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
            Instruction::Idiv { divisor, .. } | Instruction::Div { divisor, .. } => {
                let inst = if let Instruction::Idiv { .. } = self {
                    "Idiv"
                } else {
                    "Div"
                };

                write!(f, "{inst:<15}{divisor}")
            }
            Instruction::Cdq(..) => write!(f, "Cdq"),
            Instruction::Jmp(target) => write!(f, "{:<15}{target:?}", "Jmp"),
            Instruction::JmpC { code, target } => {
                write!(f, "{:<15}{target:?}", format!("Jmp{code:?}"))
            }
            Instruction::SetC { code, dst } => write!(f, "{:<15}{dst}", format!("Set{code:?}")),
            Instruction::Label(label) => write!(f, "{:<15}{label:?}", "Label"),
            Instruction::Push(op) => write!(f, "{:<15}{op}", "Push"),
            Instruction::Call(ident) => write!(f, "{:<15}{ident:?}", "Call"),
            Instruction::Ret => write!(f, "Ret"),
        }
    }
}

/// x86-64 _MIR_ operand.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Operand<'a> {
    Imm(i128),
    Register(Reg),
    Symbol {
        ident: &'a str,
    },
    Stack(isize),
    /// `.bss` / `.data` / `.rodata` _ELF_ section data.
    Data(Cow<'a, str>),
}

impl Operand<'_> {
    /// Returns `true` if the operand refers to a memory location.
    pub const fn is_memory_operand(&self) -> bool {
        matches!(self, Operand::Stack(_) | Operand::Data(_))
    }
}

impl fmt::Display for Operand<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Operand::Imm(i) => write!(f, "{i}"),
            Operand::Register(r) => write!(f, "%{r:?}"),
            Operand::Symbol { ident } => write!(f, "{ident:?}"),
            Operand::Stack(i) => write!(f, "stack({i})"),
            Operand::Data(sym) => write!(f, "{sym:?} [static]"),
        }
    }
}

/// x86-64 _MIR_ register.
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub enum Reg {
    // =====================================================================
    // ====================== Caller-saved Registers =======================
    // =====================================================================
    //
    /// `%rax` (64-bit), `%eax` (32-bit), `%ax` (16-bit), `%al` (8-bit low),
    /// `%ah` (8-bit high).
    AX,
    /// `%rcx` (64-bit), `%ecx` (32-bit), `%cx` (16-bit), `%cl` (8-bit low),
    /// `%ch` (8-bit high).
    CX,
    /// `%rdx` (64-bit), `%edx` (32-bit), `%dx` (16-bit), `%dl` (8-bit low),
    /// `%dh` (8-bit high).
    DX,
    /// `%rdi` (64-bit), `%edi` (32-bit), `%di` (16-bit), `%dil` (8-bit low).
    DI,
    /// `%rsi` (64-bit), `%esi` (32-bit), `%si` (16-bit), `%sil` (8-bit low).
    SI,
    /// `%r8` (64-bit), `%r8d` (32-bit), `%r8w` (16-bit), `%r8b` (8-bit low).
    R8,
    /// `%r9` (64-bit), `%r9d` (32-bit), `%r9w` (16-bit), `%r9b` (8-bit low).
    R9,
    /// `%r10` (64-bit), `%r10d` (32-bit), `%r10w` (16-bit), `%r10b`
    /// (8-bit low).
    R10,
    /// `%r11` (64-bit), `%r11d` (32-bit), `%r11w` (16-bit), `%r11b`
    /// (8-bit low).
    R11,
    /// `%xmm0` (128-bit).
    XMM0,
    /// `%xmm1` (128-bit).
    XMM1,
    /// `%xmm2` (128-bit).
    XMM2,
    /// `%xmm3` (128-bit).
    XMM3,
    /// `%xmm4` (128-bit).
    XMM4,
    /// `%xmm5` (128-bit).
    XMM5,
    /// `%xmm6` (128-bit).
    XMM6,
    /// `%xmm7` (128-bit).
    XMM7,
    /// `%xmm8` (128-bit).
    #[allow(unused)]
    XMM8,
    /// `%xmm9` (128-bit).
    #[allow(unused)]
    XMM9,
    /// `%xmm10` (128-bit).
    #[allow(unused)]
    XMM10,
    /// `%xmm11` (128-bit).
    #[allow(unused)]
    XMM11,
    /// `%xmm12` (128-bit).
    #[allow(unused)]
    XMM12,
    /// `%xmm13` (128-bit).
    #[allow(unused)]
    XMM13,
    /// `%xmm14` (128-bit).
    #[allow(unused)]
    XMM14,
    /// `%xmm15` (128-bit).
    XMM15,
    //
    // =====================================================================
    // ====================== Callee-saved Registers =======================
    // =====================================================================
    //
    /// `%rsp` (64-bit), `%esp` (32-bit), `%sp` (16-bit), `%spl` (8-bit).
    SP,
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
    A,
    AE,
    B,
    BE,
    P,
    #[allow(unused)]
    NP,
}

impl CondCode {
    /// Converts signed comparison codes to their unsigned equivalents.
    pub const fn convert_unsigned(self) -> CondCode {
        match self {
            CondCode::G => CondCode::A,
            CondCode::GE => CondCode::AE,
            CondCode::L => CondCode::B,
            CondCode::LE => CondCode::BE,
            CondCode::E
            | CondCode::NE
            | CondCode::A
            | CondCode::AE
            | CondCode::B
            | CondCode::BE
            | CondCode::P
            | CondCode::NP => self,
        }
    }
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
            CondCode::A => write!(f, "a"),
            CondCode::AE => write!(f, "ae"),
            CondCode::B => write!(f, "b"),
            CondCode::BE => write!(f, "be"),
            CondCode::P => write!(f, "p"),
            CondCode::NP => write!(f, "np"),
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
    DivDouble,
    And,
    Or,
    Xor,
    Shl,
    /// Right-shift (logical).
    Shr,
    /// Right-shift (arithmetic).
    Sar,
}

/// Tracks floating-point constants and their associated labels.
#[derive(Debug, Default)]
struct ConstantPool<'a> {
    constants: HashMap<u64, String>,
    items: Vec<Item<'a>>,
    next_count: usize,
}

impl ConstantPool<'_> {
    /// Returns the label associated with a floating-point constant and `true`
    /// if a new constant-pool entry was created.
    fn get_or_insert(&mut self, d: c_double) -> (String, bool) {
        match self.constants.entry(d.to_bits()) {
            Entry::Occupied(entry) => (entry.get().clone(), false),
            Entry::Vacant(entry) => {
                let label = ConstantPool::new_label(&mut self.next_count);
                entry.insert(label.clone());

                (label, true)
            }
        }
    }

    /// Generates a unique label identifier.
    fn new_label(next_count: &mut usize) -> String {
        // The `.` separator prevents collisions with user-defined labels.
        let label = format!(".LC{next_count}");
        *next_count += 1;

        label
    }
}

/// Generates x86-64 machine intermediate representation (_MIR_) from an
/// intermediate representation (_IR_).
pub fn generate_mir<'a>(ir: &'a IR<'_>, table: &SymbolTable) -> MIRx86<'a> {
    let mut program = Vec::with_capacity(ir.program.len());

    let mut fn_locals = HashSet::new();
    let mut pool = ConstantPool::default();

    for item in &ir.program {
        match item {
            ir::Item::Fn(f) => {
                fn_locals.insert(f.ident);

                let mut func = generate_mir_function(f, table, &mut pool);

                let instructions = &mut func.instructions;

                let stack_size = resolve_symbols(instructions, table);
                let padding = if stack_size & 0xF != 0 {
                    16 - (stack_size & 0xF)
                } else {
                    0
                };

                legalize_instructions(instructions);

                if stack_size + padding > 0 {
                    // NOTE: O(n) time complexity.
                    instructions.insert(
                        0,
                        Instruction::Binary {
                            sz: Size::Quadword,
                            op: BinaryOperator::Sub,
                            rhs: Operand::Imm((stack_size + padding) as i128),
                            dst: Operand::Register(Reg::SP),
                        },
                    );
                }

                program.push(Item::Fn(func));
            }
            ir::Item::Static {
                ty,
                ident,
                init,
                is_global,
            } => {
                let align = match ty {
                    Type::Int | Type::UInt => 4,
                    Type::Long | Type::ULong | Type::Double => 8,
                    Type::Fn { .. } => unreachable!(),
                };

                program.push(Item::Static {
                    label: Cow::Borrowed(ident),
                    align,
                    init: *init,
                    is_global: *is_global,
                    is_const: false,
                });
            }
        }
    }

    program.extend(pool.items);

    MIRx86 { program, fn_locals }
}

/// Generates a x86-64 _MIR_ function from an _IR_ function.
fn generate_mir_function<'a>(
    f: &'a ir::Function<'_>,
    table: &SymbolTable,
    pool: &mut ConstantPool<'_>,
) -> Function<'a> {
    let mut instructions = Vec::with_capacity(f.params.len());

    lower_ir_function_params(&f.params, &mut instructions, table);

    let mut lbl_count = 0;

    for inst in &f.body {
        match inst {
            ir::Instruction::Return(v) => {
                let (v_ty, v_sz) = ir_value_to_meta(v, table);

                let src = generate_mir_operand(v, pool);
                let dst = if Type::Double == v_ty {
                    // Under the System V ABI, floating-point return values are
                    // passed in `%xmm0`.
                    Operand::Register(Reg::XMM0)
                } else {
                    // Under the System V ABI, integer return values are passed
                    // in `%rax` for 64-bit targets and `%eax` for 32-bit
                    // targets.
                    Operand::Register(Reg::AX)
                };

                instructions.extend([Instruction::Mov { sz: v_sz, src, dst }, Instruction::Ret]);
            }
            ir::Instruction::SignExtend { src, dst } => {
                instructions.push(Instruction::MovSx {
                    src: generate_mir_operand(src, pool),
                    dst: generate_mir_operand(dst, pool),
                });
            }
            ir::Instruction::Truncate { src, dst } => {
                instructions.push(Instruction::Mov {
                    sz: Size::Longword,
                    src: generate_mir_operand(src, pool),
                    dst: generate_mir_operand(dst, pool),
                });
            }
            ir::Instruction::ZeroExtend { src, dst } => {
                instructions.push(Instruction::MovZx {
                    src: generate_mir_operand(src, pool),
                    dst: generate_mir_operand(dst, pool),
                });
            }
            ir::Instruction::IntToDouble { src, dst } => {
                instructions.push(Instruction::Cvtsi2sd {
                    sz: ir_value_to_meta(src, table).1,
                    src: generate_mir_operand(src, pool),
                    dst: generate_mir_operand(dst, pool),
                });
            }
            ir::Instruction::DoubleToInt { src, dst } => {
                instructions.push(Instruction::Cvttsd2si {
                    sz: ir_value_to_meta(dst, table).1,
                    src: generate_mir_operand(src, pool),
                    dst: generate_mir_operand(dst, pool),
                });
            }
            ir::Instruction::UnsignedToDouble { src, dst } => {
                let (src_ty, _) = ir_value_to_meta(src, table);

                let src = generate_mir_operand(src, pool);
                let dst = generate_mir_operand(dst, pool);

                if Type::UInt == src_ty {
                    instructions.extend([
                        Instruction::MovZx {
                            src,
                            dst: Operand::Register(Reg::AX),
                        },
                        Instruction::Cvtsi2sd {
                            sz: Size::Quadword,
                            src: Operand::Register(Reg::AX),
                            dst,
                        },
                    ]);
                } else {
                    // The `.` separator prevents collisions with user-defined
                    // labels.
                    let lbl_1 = format!("{}.u_to_d.out_of_range.{}", f.ident, lbl_count);
                    lbl_count += 1;

                    // The `.` separator prevents collisions with user-defined
                    // labels.
                    let lbl_2 = format!("{}.u_to_d.end.{}", f.ident, lbl_count);
                    lbl_count += 1;

                    instructions.extend([
                        Instruction::Cmp {
                            sz: Size::Quadword,
                            rhs: Operand::Imm(0),
                            lhs: src.clone(),
                        },
                        Instruction::JmpC {
                            code: CondCode::L,
                            target: Cow::Owned(lbl_1.clone()),
                        },
                        Instruction::Cvtsi2sd {
                            sz: Size::Quadword,
                            src: src.clone(),
                            dst: dst.clone(),
                        },
                        Instruction::Jmp(Cow::Owned(lbl_2.clone())),
                        Instruction::Label(Cow::Owned(lbl_1)),
                        Instruction::Mov {
                            sz: Size::Quadword,
                            src,
                            dst: Operand::Register(Reg::AX),
                        },
                        Instruction::Mov {
                            sz: Size::Quadword,
                            src: Operand::Register(Reg::AX),
                            dst: Operand::Register(Reg::DX),
                        },
                        Instruction::Binary {
                            sz: Size::Quadword,
                            op: BinaryOperator::Shr,
                            rhs: Operand::Imm(1),
                            dst: Operand::Register(Reg::DX),
                        },
                        Instruction::Binary {
                            sz: Size::Quadword,
                            op: BinaryOperator::And,
                            rhs: Operand::Imm(1),
                            dst: Operand::Register(Reg::AX),
                        },
                        Instruction::Binary {
                            sz: Size::Quadword,
                            op: BinaryOperator::Or,
                            rhs: Operand::Register(Reg::AX),
                            dst: Operand::Register(Reg::DX),
                        },
                        Instruction::Cvtsi2sd {
                            sz: Size::Quadword,
                            src: Operand::Register(Reg::DX),
                            dst: dst.clone(),
                        },
                        Instruction::Binary {
                            sz: Size::Double,
                            op: BinaryOperator::Add,
                            rhs: dst.clone(),
                            dst,
                        },
                        Instruction::Label(Cow::Owned(lbl_2)),
                    ]);
                }
            }
            ir::Instruction::DoubleToUnsigned { src, dst } => {
                let (dst_ty, _) = ir_value_to_meta(dst, table);

                let src = generate_mir_operand(src, pool);
                let dst = generate_mir_operand(dst, pool);

                if Type::UInt == dst_ty {
                    instructions.extend([
                        Instruction::Cvttsd2si {
                            sz: Size::Quadword,
                            src,
                            dst: Operand::Register(Reg::AX),
                        },
                        Instruction::Mov {
                            sz: Size::Longword,
                            src: Operand::Register(Reg::AX),
                            dst,
                        },
                    ]);
                } else {
                    // The `.` separator prevents collisions with user-defined
                    // labels.
                    let lbl_1 = format!("{}.d_to_u.out_of_range.{}", f.ident, lbl_count);
                    lbl_count += 1;

                    // The `.` separator prevents collisions with user-defined
                    // labels.
                    let lbl_2 = format!("{}.d_to_u.end.{}", f.ident, lbl_count);
                    lbl_count += 1;

                    let label = ConstantPool::new_label(&mut pool.next_count);
                    pool.items.push(Item::Static {
                        label: Cow::Owned(label.clone()),
                        align: 8,
                        init: StaticInit::Double(9_223_372_036_854_775_808.0),
                        is_global: false,
                        is_const: true,
                    });

                    let upper_bound_const = Operand::Data(Cow::Owned(label));

                    instructions.extend([
                        Instruction::Cmp {
                            sz: Size::Double,
                            rhs: upper_bound_const.clone(),
                            lhs: src.clone(),
                        },
                        Instruction::JmpC {
                            code: CondCode::AE,
                            target: Cow::Owned(lbl_1.clone()),
                        },
                        Instruction::Cvttsd2si {
                            sz: Size::Quadword,
                            src: src.clone(),
                            dst: dst.clone(),
                        },
                        Instruction::Jmp(Cow::Owned(lbl_2.clone())),
                        Instruction::Label(Cow::Owned(lbl_1)),
                        Instruction::Mov {
                            sz: Size::Double,
                            src,
                            dst: Operand::Register(Reg::XMM0),
                        },
                        Instruction::Binary {
                            sz: Size::Double,
                            op: BinaryOperator::Sub,
                            rhs: upper_bound_const.clone(),
                            dst: Operand::Register(Reg::XMM0),
                        },
                        Instruction::Cvttsd2si {
                            sz: Size::Quadword,
                            src: Operand::Register(Reg::XMM0),
                            dst: dst.clone(),
                        },
                        Instruction::Binary {
                            sz: Size::Quadword,
                            op: BinaryOperator::Add,
                            rhs: Operand::Imm(9_223_372_036_854_775_808),
                            dst,
                        },
                        Instruction::Label(Cow::Owned(lbl_2)),
                    ]);
                }
            }
            ir::Instruction::Unary { op, src, dst } => {
                let (src_ty, src_sz) = ir_value_to_meta(src, table);
                let (_, dst_sz) = ir_value_to_meta(dst, table);

                let src = generate_mir_operand(src, pool);
                let dst = generate_mir_operand(dst, pool);

                if matches!(op, ast::UnaryOperator::Not) {
                    if Type::Double == src_ty {
                        // The `.` separator prevents collisions with
                        // user-defined labels.
                        let label = format!("{}.not.end.{}", f.ident, lbl_count);
                        lbl_count += 1;

                        instructions.extend([
                            Instruction::Binary {
                                sz: src_sz,
                                op: BinaryOperator::Xor,
                                rhs: Operand::Register(Reg::XMM0),
                                dst: Operand::Register(Reg::XMM0),
                            },
                            Instruction::Cmp {
                                sz: src_sz,
                                rhs: src,
                                lhs: Operand::Register(Reg::XMM0),
                            },
                            Instruction::Mov {
                                sz: dst_sz,
                                src: Operand::Imm(0),
                                dst: dst.clone(),
                            },
                            Instruction::JmpC {
                                code: CondCode::P,
                                target: Cow::Owned(label.clone()),
                            },
                            Instruction::SetC {
                                code: CondCode::E,
                                dst,
                            },
                            Instruction::Label(Cow::Owned(label)),
                        ]);
                    } else {
                        instructions.extend([
                            Instruction::Cmp {
                                sz: src_sz,
                                rhs: Operand::Imm(0),
                                lhs: src,
                            },
                            Instruction::Mov {
                                sz: dst_sz,
                                src: Operand::Imm(0),
                                dst: dst.clone(),
                            },
                            Instruction::SetC {
                                code: CondCode::E,
                                dst,
                            },
                        ]);
                    }
                } else {
                    let op = match op {
                        ast::UnaryOperator::Complement => UnaryOperator::Not,
                        ast::UnaryOperator::Negate => UnaryOperator::Neg,
                        _ => unreachable!(
                            "increment/decrement should already be lowered to an add/sub instruction"
                        ),
                    };

                    if UnaryOperator::Neg == op && Type::Double == src_ty {
                        let label = ConstantPool::new_label(&mut pool.next_count);
                        pool.items.push(Item::Static {
                            label: Cow::Owned(label.clone()),
                            align: 16,
                            init: StaticInit::Double(-0.0),
                            is_global: false,
                            is_const: true,
                        });

                        instructions.extend([
                            Instruction::Mov {
                                sz: src_sz,
                                src,
                                dst: dst.clone(),
                            },
                            Instruction::Binary {
                                sz: src_sz,
                                op: BinaryOperator::Xor,
                                rhs: Operand::Data(Cow::Owned(label)),
                                dst,
                            },
                        ]);
                    } else {
                        instructions.extend([
                            Instruction::Mov {
                                sz: src_sz,
                                src,
                                dst: dst.clone(),
                            },
                            Instruction::Unary {
                                sz: src_sz,
                                op,
                                dst,
                            },
                        ]);
                    }
                }
            }
            ir::Instruction::Binary { op, lhs, rhs, dst } => {
                let (lhs_ty, lhs_sz) = ir_value_to_meta(lhs, table);
                let (_, dst_sz) = ir_value_to_meta(dst, table);

                let is_signed = lhs_ty.is_signed();

                let dst = generate_mir_operand(dst, pool);

                match op {
                    ast::BinaryOperator::Divide | ast::BinaryOperator::Modulo => {
                        if Type::Double == lhs_ty && ast::BinaryOperator::Divide == *op {
                            instructions.extend([
                                Instruction::Mov {
                                    sz: lhs_sz,
                                    src: generate_mir_operand(lhs, pool),
                                    dst: dst.clone(),
                                },
                                Instruction::Binary {
                                    sz: lhs_sz,
                                    op: BinaryOperator::DivDouble,
                                    rhs: generate_mir_operand(rhs, pool),
                                    dst,
                                },
                            ]);
                        } else {
                            let src = if matches!(op, ast::BinaryOperator::Divide) {
                                // Quotient placed in `%eax`.
                                Operand::Register(Reg::AX)
                            } else {
                                // Remainder placed in `%edx`.
                                Operand::Register(Reg::DX)
                            };

                            if is_signed {
                                instructions.extend([
                                    Instruction::Mov {
                                        sz: lhs_sz,
                                        src: generate_mir_operand(lhs, pool),
                                        dst: Operand::Register(Reg::AX),
                                    },
                                    Instruction::Cdq(lhs_sz),
                                    Instruction::Idiv {
                                        sz: lhs_sz,
                                        divisor: generate_mir_operand(rhs, pool),
                                    },
                                    Instruction::Mov {
                                        sz: lhs_sz,
                                        src,
                                        dst,
                                    },
                                ]);
                            } else {
                                instructions.extend([
                                    Instruction::Mov {
                                        sz: lhs_sz,
                                        src: generate_mir_operand(lhs, pool),
                                        dst: Operand::Register(Reg::AX),
                                    },
                                    Instruction::Mov {
                                        sz: lhs_sz,
                                        src: Operand::Imm(0),
                                        dst: Operand::Register(Reg::DX),
                                    },
                                    Instruction::Div {
                                        sz: lhs_sz,
                                        divisor: generate_mir_operand(rhs, pool),
                                    },
                                    Instruction::Mov {
                                        sz: lhs_sz,
                                        src,
                                        dst,
                                    },
                                ]);
                            }
                        }
                    }
                    ast::BinaryOperator::OrdGreater
                    | ast::BinaryOperator::OrdLess
                    | ast::BinaryOperator::OrdLessEq
                    | ast::BinaryOperator::OrdGreaterEq
                    | ast::BinaryOperator::Eq
                    | ast::BinaryOperator::NotEq => {
                        let mut cc = match op {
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

                        if !is_signed || Type::Double == lhs_ty {
                            cc = cc.convert_unsigned();
                        }

                        instructions.extend([
                            Instruction::Cmp {
                                sz: lhs_sz,
                                rhs: generate_mir_operand(rhs, pool),
                                lhs: generate_mir_operand(lhs, pool),
                            },
                            Instruction::Mov {
                                sz: dst_sz,
                                src: Operand::Imm(0),
                                dst: dst.clone(),
                            },
                        ]);

                        if Type::Double == lhs_ty {
                            match cc {
                                CondCode::B | CondCode::BE | CondCode::E => {
                                    // The `.` separator prevents collisions
                                    // with user-defined labels.
                                    let label = format!("{}.cmp.end.{}", f.ident, lbl_count);
                                    lbl_count += 1;

                                    instructions.extend([
                                        Instruction::JmpC {
                                            code: CondCode::P,
                                            target: Cow::Owned(label.clone()),
                                        },
                                        Instruction::SetC { code: cc, dst },
                                        Instruction::Label(Cow::Owned(label)),
                                    ]);
                                }
                                CondCode::NE => {
                                    // The `.` separator prevents collisions
                                    // with user-defined labels.
                                    let true_label = format!("{}.cmp.true.{}", f.ident, lbl_count);
                                    lbl_count += 1;

                                    // The `.` separator prevents collisions
                                    // with user-defined labels.
                                    let end_label = format!("{}.cmp.end.{}", f.ident, lbl_count);
                                    lbl_count += 1;

                                    instructions.extend([
                                        Instruction::JmpC {
                                            code: CondCode::P,
                                            target: Cow::Owned(true_label.clone()),
                                        },
                                        Instruction::SetC {
                                            code: CondCode::NE,
                                            dst: dst.clone(),
                                        },
                                        Instruction::Jmp(Cow::Owned(end_label.clone())),
                                        Instruction::Label(Cow::Owned(true_label)),
                                        Instruction::Mov {
                                            sz: dst_sz,
                                            src: Operand::Imm(1),
                                            dst,
                                        },
                                        Instruction::Label(Cow::Owned(end_label)),
                                    ]);
                                }
                                CondCode::A | CondCode::AE => {
                                    instructions.push(Instruction::SetC { code: cc, dst });
                                }
                                _ => unreachable!("unexpected floating-point condition code"),
                            }
                        } else {
                            instructions.push(Instruction::SetC { code: cc, dst });
                        }
                    }
                    _ => {
                        let mut op = ast_to_mir_binop(*op).unwrap_or_else(|| {
                            panic!(
                                "ast::BinaryOperator '{op:?}' could not be converted to mir::BinaryOperator"
                            );
                        });

                        if op == BinaryOperator::Sar && !is_signed {
                            op = BinaryOperator::Shr;
                        }

                        instructions.extend([
                            Instruction::Mov {
                                sz: lhs_sz,
                                src: generate_mir_operand(lhs, pool),
                                dst: dst.clone(),
                            },
                            Instruction::Binary {
                                sz: lhs_sz,
                                op,
                                rhs: generate_mir_operand(rhs, pool),
                                dst,
                            },
                        ]);
                    }
                }
            }
            ir::Instruction::Copy { src, dst } => {
                instructions.push(Instruction::Mov {
                    sz: ir_value_to_meta(src, table).1,
                    src: generate_mir_operand(src, pool),
                    dst: generate_mir_operand(dst, pool),
                });
            }
            ir::Instruction::Jump(label) => {
                instructions.push(Instruction::Jmp(Cow::Borrowed(label.as_str())));
            }
            ir::Instruction::JumpIfZero { cond, target }
            | ir::Instruction::JumpIfNotZero { cond, target } => {
                let code = if let ir::Instruction::JumpIfZero { .. } = inst {
                    CondCode::E
                } else {
                    CondCode::NE
                };

                let (cond_ty, cond_sz) = ir_value_to_meta(cond, table);

                if Type::Double == cond_ty {
                    instructions.extend([
                        Instruction::Binary {
                            sz: cond_sz,
                            op: BinaryOperator::Xor,
                            rhs: Operand::Register(Reg::XMM0),
                            dst: Operand::Register(Reg::XMM0),
                        },
                        Instruction::Cmp {
                            sz: cond_sz,
                            rhs: generate_mir_operand(cond, pool),
                            lhs: Operand::Register(Reg::XMM0),
                        },
                    ]);

                    if CondCode::E == code {
                        // The `.` separator prevents collisions with
                        // user-defined labels.
                        let label = format!("{}.jz.end.{}", f.ident, lbl_count);
                        lbl_count += 1;

                        instructions.extend([
                            Instruction::JmpC {
                                code: CondCode::P,
                                target: Cow::Owned(label.clone()),
                            },
                            Instruction::JmpC {
                                code: CondCode::E,
                                target: Cow::Borrowed(target.as_str()),
                            },
                            Instruction::Label(Cow::Owned(label)),
                        ]);
                    } else {
                        instructions.extend([
                            Instruction::JmpC {
                                code: CondCode::P,
                                target: Cow::Borrowed(target.as_str()),
                            },
                            Instruction::JmpC {
                                code: CondCode::NE,
                                target: Cow::Borrowed(target.as_str()),
                            },
                        ]);
                    }
                } else {
                    instructions.extend([
                        Instruction::Cmp {
                            sz: cond_sz,
                            rhs: Operand::Imm(0),
                            lhs: generate_mir_operand(cond, pool),
                        },
                        Instruction::JmpC {
                            code,
                            target: Cow::Borrowed(target.as_str()),
                        },
                    ]);
                }
            }
            ir::Instruction::Label(label) => {
                instructions.push(Instruction::Label(Cow::Borrowed(label.as_str())));
            }
            ir::Instruction::FnCall { ident, args, dst } => {
                // Under the System V ABI, the first six integer function
                // arguments are passed in the following registers:
                //
                // 64-bit: `%rdi`, `%rsi`, `%rdx`, `%rcx`, `%r8`,  `%r9`
                // 32-bit: `%edi`, `%esi`, `%edx`, `%ecx`, `%r8d`, `%r9d`
                let int_regs = [Reg::DI, Reg::SI, Reg::DX, Reg::CX, Reg::R8, Reg::R9];

                // Under the System V ABI, the first eight floating-point and
                // vector function arguments are passed in the following
                // registers:
                //
                // `%xmm0`, `%xmm1`, `%xmm2`, `%xmm3`,
                // `%xmm4`, `%xmm5`, `%xmm6`, `%xmm7`
                let double_regs = [
                    Reg::XMM0,
                    Reg::XMM1,
                    Reg::XMM2,
                    Reg::XMM3,
                    Reg::XMM4,
                    Reg::XMM5,
                    Reg::XMM6,
                    Reg::XMM7,
                ];

                let mut int_bound = int_regs.len();
                let mut double_bound = double_regs.len();
                let mut stack_arg_indices = vec![];

                let padding_idx = instructions.len();

                for (i, arg) in args.iter().enumerate() {
                    let (arg_ty, arg_sz) = ir_value_to_meta(arg, table);

                    if Type::Double == arg_ty {
                        if double_bound == 0 {
                            stack_arg_indices.push(i);
                        } else {
                            instructions.push(Instruction::Mov {
                                sz: arg_sz,
                                src: generate_mir_operand(arg, pool),
                                dst: Operand::Register(
                                    double_regs[double_regs.len() - double_bound],
                                ),
                            });

                            double_bound -= 1;
                        }
                    } else if int_bound == 0 {
                        stack_arg_indices.push(i);
                    } else {
                        instructions.push(Instruction::Mov {
                            sz: arg_sz,
                            src: generate_mir_operand(arg, pool),
                            dst: Operand::Register(int_regs[int_regs.len() - int_bound]),
                        });

                        int_bound -= 1;
                    }
                }

                let stack_args = stack_arg_indices.len();

                let needs_padding = (stack_args % 2) == 1;
                if needs_padding {
                    // Add padding to maintain the 16-byte stack alignment
                    // required by the System V ABI.
                    instructions.insert(
                        padding_idx,
                        Instruction::Binary {
                            sz: Size::Quadword,
                            op: BinaryOperator::Sub,
                            rhs: Operand::Imm(8),
                            dst: Operand::Register(Reg::SP),
                        },
                    );
                }

                // Additional parameters are passed from the stack in
                // right-to-left order.
                for i in stack_arg_indices.into_iter().rev() {
                    let arg = &args[i];

                    let (_, arg_sz) = ir_value_to_meta(arg, table);
                    let mir_arg = generate_mir_operand(arg, pool);

                    match &mir_arg {
                        Operand::Register(_) | Operand::Imm(_) => {
                            instructions.push(Instruction::Push(mir_arg));
                        }
                        _ if matches!(arg_sz, Size::Quadword | Size::Double) => {
                            instructions.push(Instruction::Push(mir_arg));
                        }
                        // The `pushq` instruction operates on 8-byte operands.
                        // Pushing a 4-byte stack value directly would also
                        // include the adjacent 4 bytes. Move the value into
                        // AX first, then push the register.
                        _ => {
                            instructions.extend([
                                Instruction::Mov {
                                    sz: arg_sz,
                                    src: mir_arg,
                                    dst: Operand::Register(Reg::AX),
                                },
                                Instruction::Push(Operand::Register(Reg::AX)),
                            ]);
                        }
                    }
                }

                instructions.push(Instruction::Call(ident));

                // Restore the stack pointer by releasing the space allocated
                // for stack-passed arguments and any alignment padding. This
                // preserves the 16-byte alignment required by subsequent `call`
                // instructions before the function epilogue.
                let bytes_dealloc = 8 * stack_args + (if needs_padding { 8 } else { 0 });
                if bytes_dealloc != 0 {
                    instructions.push(Instruction::Binary {
                        sz: Size::Quadword,
                        op: BinaryOperator::Add,
                        rhs: Operand::Imm(bytes_dealloc.cast_signed() as i128),
                        dst: Operand::Register(Reg::SP),
                    });
                }

                let (dst_ty, dst_sz) = ir_value_to_meta(dst, table);

                let src = if Type::Double == dst_ty {
                    Operand::Register(Reg::XMM0)
                } else {
                    Operand::Register(Reg::AX)
                };

                instructions.push(Instruction::Mov {
                    sz: dst_sz,
                    src,
                    dst: generate_mir_operand(dst, pool),
                });
            }
        }
    }

    Function {
        label: f.ident,
        instructions,
        is_global: f.is_global,
    }
}

/// Generates a x86-64 _MIR_ operand from an _IR_ value.
fn generate_mir_operand<'a>(val: &'a ir::Value<'_>, pool: &mut ConstantPool<'_>) -> Operand<'a> {
    match val {
        ir::Value::Constant(v) => match v {
            types::ConstantValue::Int(i) => Operand::Imm(i128::from(*i)),
            types::ConstantValue::Long(i) => Operand::Imm(i128::from(*i)),
            types::ConstantValue::UInt(i) => Operand::Imm(i128::from(*i)),
            types::ConstantValue::ULong(i) => Operand::Imm(i128::from(*i)),
            types::ConstantValue::Double(i) => {
                let (label, created) = pool.get_or_insert(*i);
                if created {
                    pool.items.push(Item::Static {
                        label: Cow::Owned(label.clone()),
                        align: 8,
                        init: StaticInit::Double(*i),
                        is_global: false,
                        is_const: true,
                    });
                }

                Operand::Data(Cow::Owned(label))
            }
        },
        ir::Value::Var { ident } => Operand::Symbol {
            ident: ident.borrow(),
        },
    }
}

/// Lowers _IR_ function parameters into x86-64 _MIR_ instructions, appending to
/// `out`.
fn lower_ir_function_params<'a>(
    params: &'a [&str],
    out: &mut Vec<Instruction<'a>>,
    table: &SymbolTable,
) {
    if params.is_empty() {
        return;
    }

    // Under the System V ABI, the first six integer function arguments are
    // received in the following registers:
    //
    // 64-bit: `%rdi`, `%rsi`, `%rdx`, `%rcx`, `%r8`,  `%r9`
    // 32-bit: `%edi`, `%esi`, `%edx`, `%ecx`, `%r8d`, `%r9d`
    let int_regs = [Reg::DI, Reg::SI, Reg::DX, Reg::CX, Reg::R8, Reg::R9];

    // Under the System V ABI, the first eight floating-point and vector
    // function arguments are received in the following registers:
    //
    // `%xmm0`, `%xmm1`, `%xmm2`, `%xmm3`, `%xmm4`, `%xmm5`, `%xmm6`, `%xmm7`
    let double_regs = [
        Reg::XMM0,
        Reg::XMM1,
        Reg::XMM2,
        Reg::XMM3,
        Reg::XMM4,
        Reg::XMM5,
        Reg::XMM6,
        Reg::XMM7,
    ];

    let mut int_bound = int_regs.len();
    let mut double_bound = double_regs.len();
    let mut stack_param_indices = vec![];

    for (i, param) in params.iter().enumerate() {
        let (param_ty, param_sz) = symbol_to_meta(param, table);

        if Type::Double == param_ty {
            if double_bound == 0 {
                stack_param_indices.push(i);
            } else {
                out.push(Instruction::Mov {
                    sz: param_sz,
                    src: Operand::Register(double_regs[double_regs.len() - double_bound]),
                    dst: Operand::Symbol { ident: param },
                });

                double_bound -= 1;
            }
        } else if int_bound == 0 {
            stack_param_indices.push(i);
        } else {
            out.push(Instruction::Mov {
                sz: param_sz,
                src: Operand::Register(int_regs[int_regs.len() - int_bound]),
                dst: Operand::Symbol { ident: param },
            });

            int_bound -= 1;
        }
    }

    // The `call` instruction pushes an 8-byte return address onto the stack,
    // and the function prologue saves the caller's base pointer. Therefore, the
    // first stack-passed parameter is located at `16(%rbp)`.
    let mut offset = 16;

    // Additional parameters are retrieved from the stack in right-to-left
    // order.
    for i in stack_param_indices {
        let param = params[i];
        let (_, param_sz) = symbol_to_meta(param, table);

        out.push(Instruction::Mov {
            sz: param_sz,
            src: Operand::Stack(offset),
            dst: Operand::Symbol { ident: param },
        });

        // NOTE: Each stack parameter occupies an 8-byte slot.
        offset += 8;
    }
}

/// Converts the given symbol to its corresponding `Type` and assembly operand
/// size.
fn symbol_to_meta(ident: &str, table: &SymbolTable) -> (Type, Size) {
    let ty = table
        .get(ident)
        .expect("semantic analysis guarantees that the identifier is in the symbol table")
        .ty
        .clone();

    let size = match ty {
        Type::Int | Type::UInt => Size::Longword,
        Type::Long | Type::ULong => Size::Quadword,
        Type::Double => Size::Double,
        Type::Fn { .. } => panic!("function type should not be used as operand"),
    };

    (ty, size)
}

/// Converts the given _IR_ value to its corresponding `Type` and assembly
/// operand size.
fn ir_value_to_meta(val: &ir::Value<'_>, table: &SymbolTable) -> (Type, Size) {
    match val {
        ir::Value::Constant(v) => match v {
            types::ConstantValue::Int(_) => (Type::Int, Size::Longword),
            types::ConstantValue::UInt(_) => (Type::UInt, Size::Longword),
            types::ConstantValue::Long(_) => (Type::Long, Size::Quadword),
            types::ConstantValue::ULong(_) => (Type::ULong, Size::Quadword),
            types::ConstantValue::Double(_) => (Type::Double, Size::Double),
        },
        ir::Value::Var { ident } => symbol_to_meta(ident, table),
    }
}

/// Resolves symbolic operands in x86-64 _MIR_ instructions with their
/// corresponding locations in the virtual address space, returning the total
/// stack space allocated.
fn resolve_symbols(instructions: &mut Vec<Instruction<'_>>, table: &SymbolTable) -> isize {
    let mut offsets: HashMap<&str, isize> = HashMap::default();
    let mut stack_size = 0;

    let mut resolve_symbol = |ident| {
        let info = table
            .get(ident)
            .expect("semantic analysis guarantees that the identifier is in the symbol table");

        if info.duration == Some(StorageDuration::Static) {
            Operand::Data(Cow::Borrowed(ident))
        } else {
            let offset = match offsets.entry(ident) {
                Entry::Occupied(entry) => *entry.get(),
                Entry::Vacant(entry) => {
                    let (size, align) = match &info.ty {
                        Type::Int | Type::UInt => (4, 4),
                        Type::Long | Type::ULong | Type::Double => (8, 8),
                        Type::Fn { .. } => unreachable!(),
                    };

                    // NOTE: Ensures the stack allocation satisfies the type's
                    // alignment requirement.
                    stack_size = (stack_size + align - 1) / align * align;
                    stack_size += size;

                    entry.insert(-stack_size);
                    -stack_size
                }
            };

            Operand::Stack(offset)
        }
    };

    for inst in instructions {
        match inst {
            Instruction::Mov { src, dst, .. }
            | Instruction::MovSx { src, dst }
            | Instruction::MovZx { src, dst }
            | Instruction::Cvttsd2si { src, dst, .. }
            | Instruction::Cvtsi2sd { src, dst, .. } => {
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
            Instruction::Cmp { rhs, lhs, .. } => {
                if let Operand::Symbol { ident, .. } = rhs {
                    *rhs = resolve_symbol(ident);
                }

                if let Operand::Symbol { ident, .. } = lhs {
                    *lhs = resolve_symbol(ident);
                }
            }
            Instruction::Idiv { divisor, .. } | Instruction::Div { divisor, .. } => {
                if let Operand::Symbol { ident } = divisor {
                    *divisor = resolve_symbol(ident);
                }
            }
            Instruction::Push(op) => {
                if let Operand::Symbol { ident, .. } = op {
                    *op = resolve_symbol(ident);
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
    // Returns `true` if an immediate operand fits in a signed 32-bit integer.
    fn fits_sign_extended_imm32(op: &Operand<'_>) -> bool {
        // NOTE: Certain x86-64 instructions (e.g., `addq`, `imulq`, `subq`,
        // `cmpq`, and `pushq`) sign-extend 32-bit immediates to 64-bits. Using
        // an immediate that does not fit in a signed 32-bit integer would
        // change its value.
        matches!(
            op,
            Operand::Imm(i) if c_int::try_from(*i).is_ok()
        )
    }

    let mut i = 0;

    while i < instructions.len() {
        let inst = &mut instructions[i];

        match inst {
            Instruction::Mov { sz, src, .. }
                if *sz == Size::Longword
                    && matches!(src, Operand::Imm(_))
                    && !fits_sign_extended_imm32(src) =>
            {
                if let Operand::Imm(i) = src {
                    *src = Operand::Imm(i128::from(*i as c_int));
                }
            }
            Instruction::Mov { sz, src, dst }
                if dst.is_memory_operand()
                    && (src.is_memory_operand()
                        || (matches!(sz, Size::Quadword)
                            && matches!(src, Operand::Imm(_))
                            && !fits_sign_extended_imm32(src))) =>
            {
                let sz = *sz;
                let src = src.clone();
                let dst = dst.clone();

                let reg = if Size::Double == sz {
                    Operand::Register(Reg::XMM15)
                } else {
                    Operand::Register(Reg::R10)
                };

                instructions.splice(
                    i..=i,
                    [
                        Instruction::Mov {
                            sz,
                            src,
                            dst: reg.clone(),
                        },
                        Instruction::Mov { sz, src: reg, dst },
                    ],
                );
            }
            Instruction::MovSx { src, dst }
                if matches!(src, Operand::Imm(_)) || dst.is_memory_operand() =>
            {
                let src = src.clone();
                let dst = dst.clone();

                match (matches!(src, Operand::Imm(_)), dst.is_memory_operand()) {
                    (true, true) => {
                        instructions.splice(
                            i..=i,
                            [
                                Instruction::Mov {
                                    sz: Size::Longword,
                                    src,
                                    dst: Operand::Register(Reg::R10),
                                },
                                Instruction::MovSx {
                                    src: Operand::Register(Reg::R10),
                                    dst: Operand::Register(Reg::R11),
                                },
                                Instruction::Mov {
                                    sz: Size::Quadword,
                                    src: Operand::Register(Reg::R11),
                                    dst,
                                },
                            ],
                        );
                    }
                    (true, false) => {
                        instructions.splice(
                            i..=i,
                            [
                                Instruction::Mov {
                                    sz: Size::Longword,
                                    src,
                                    dst: Operand::Register(Reg::R10),
                                },
                                Instruction::MovSx {
                                    src: Operand::Register(Reg::R10),
                                    dst,
                                },
                            ],
                        );
                    }
                    (false, true) => {
                        instructions.splice(
                            i..=i,
                            [
                                Instruction::MovSx {
                                    src,
                                    dst: Operand::Register(Reg::R10),
                                },
                                Instruction::Mov {
                                    sz: Size::Quadword,
                                    src: Operand::Register(Reg::R10),
                                    dst,
                                },
                            ],
                        );
                    }
                    (false, false) => unreachable!(),
                }
            }
            Instruction::MovZx { src, dst }
                if dst.is_memory_operand() || matches!(dst, Operand::Register(_)) =>
            {
                let src = src.clone();
                let dst = dst.clone();

                if matches!(dst, Operand::Register(_)) {
                    instructions.splice(
                        i..=i,
                        [Instruction::Mov {
                            sz: Size::Longword,
                            src,
                            dst,
                        }],
                    );
                } else {
                    instructions.splice(
                        i..=i,
                        [
                            Instruction::Mov {
                                sz: Size::Longword,
                                src,
                                dst: Operand::Register(Reg::R11),
                            },
                            Instruction::Mov {
                                sz: Size::Quadword,
                                src: Operand::Register(Reg::R11),
                                dst,
                            },
                        ],
                    );
                }
            }
            Instruction::Cvttsd2si { sz, src, dst } if dst.is_memory_operand() => {
                let sz = *sz;
                let src = src.clone();
                let dst = dst.clone();

                instructions.splice(
                    i..=i,
                    [
                        Instruction::Cvttsd2si {
                            sz,
                            src,
                            dst: Operand::Register(Reg::R11),
                        },
                        Instruction::Mov {
                            sz,
                            src: Operand::Register(Reg::R11),
                            dst,
                        },
                    ],
                );
            }
            Instruction::Cvtsi2sd { sz, src, dst }
                if matches!(src, Operand::Imm(_)) || dst.is_memory_operand() =>
            {
                let sz = *sz;
                let src = src.clone();
                let dst = dst.clone();

                match (matches!(src, Operand::Imm(_)), dst.is_memory_operand()) {
                    (true, true) => {
                        instructions.splice(
                            i..=i,
                            [
                                Instruction::Mov {
                                    sz,
                                    src,
                                    dst: Operand::Register(Reg::R10),
                                },
                                Instruction::Cvtsi2sd {
                                    sz,
                                    src: Operand::Register(Reg::R10),
                                    dst: Operand::Register(Reg::XMM15),
                                },
                                Instruction::Mov {
                                    sz: Size::Double,
                                    src: Operand::Register(Reg::XMM15),
                                    dst,
                                },
                            ],
                        );
                    }
                    (true, false) => {
                        instructions.splice(
                            i..=i,
                            [
                                Instruction::Mov {
                                    sz,
                                    src,
                                    dst: Operand::Register(Reg::R10),
                                },
                                Instruction::Cvtsi2sd {
                                    sz,
                                    src: Operand::Register(Reg::R10),
                                    dst,
                                },
                            ],
                        );
                    }
                    (false, true) => {
                        instructions.splice(
                            i..=i,
                            [
                                Instruction::Cvtsi2sd {
                                    sz,
                                    src,
                                    dst: Operand::Register(Reg::XMM15),
                                },
                                Instruction::Mov {
                                    sz: Size::Double,
                                    src: Operand::Register(Reg::XMM15),
                                    dst,
                                },
                            ],
                        );
                    }
                    (false, false) => unreachable!(),
                }
            }
            Instruction::Idiv { sz, divisor } | Instruction::Div { sz, divisor }
                if matches!(divisor, Operand::Imm(_)) =>
            {
                let sz = *sz;
                let divisor = divisor.clone();

                let instruction = match instructions[i] {
                    Instruction::Idiv { .. } => Instruction::Idiv {
                        sz,
                        divisor: Operand::Register(Reg::R10),
                    },
                    Instruction::Div { .. } => Instruction::Div {
                        sz,
                        divisor: Operand::Register(Reg::R10),
                    },
                    _ => unreachable!(),
                };

                instructions.splice(
                    i..=i,
                    [
                        Instruction::Mov {
                            sz,
                            src: divisor,
                            dst: Operand::Register(Reg::R10),
                        },
                        instruction,
                    ],
                );
            }
            Instruction::Binary { sz, op, rhs, dst }
                if *sz == Size::Double
                    && matches!(
                        op,
                        BinaryOperator::Add
                            | BinaryOperator::Sub
                            | BinaryOperator::Imul
                            | BinaryOperator::DivDouble
                            | BinaryOperator::Xor
                    )
                    && !matches!(dst, Operand::Register(_)) =>
            {
                let sz = *sz;
                let rhs = rhs.clone();
                let dst = dst.clone();
                let op = *op;

                instructions.splice(
                    i..=i,
                    [
                        Instruction::Mov {
                            sz,
                            src: dst.clone(),
                            dst: Operand::Register(Reg::XMM15),
                        },
                        Instruction::Binary {
                            sz,
                            op,
                            rhs,
                            dst: Operand::Register(Reg::XMM15),
                        },
                        Instruction::Mov {
                            sz,
                            src: Operand::Register(Reg::XMM15),
                            dst,
                        },
                    ],
                );
            }
            Instruction::Binary { sz, op, rhs, dst }
                if *sz == Size::Quadword
                    && matches!(
                        op,
                        BinaryOperator::Add
                            | BinaryOperator::Sub
                            | BinaryOperator::Imul
                            | BinaryOperator::And
                            | BinaryOperator::Or
                            | BinaryOperator::Xor
                    )
                    && matches!(rhs, Operand::Imm(_))
                    && !fits_sign_extended_imm32(rhs) =>
            {
                let sz = *sz;
                let rhs = rhs.clone();
                let dst = dst.clone();
                let op = *op;

                instructions.splice(
                    i..=i,
                    [
                        Instruction::Mov {
                            sz: Size::Quadword,
                            src: rhs,
                            dst: Operand::Register(Reg::R10),
                        },
                        Instruction::Binary {
                            sz,
                            op,
                            rhs: Operand::Register(Reg::R10),
                            dst,
                        },
                    ],
                );
            }
            Instruction::Binary { sz, op, rhs, dst }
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
                let sz = *sz;
                let rhs = rhs.clone();
                let dst = dst.clone();
                let op = *op;

                instructions.splice(
                    i..=i,
                    [
                        Instruction::Mov {
                            sz,
                            src: rhs,
                            dst: Operand::Register(Reg::R10),
                        },
                        Instruction::Binary {
                            sz,
                            op,
                            rhs: Operand::Register(Reg::R10),
                            dst,
                        },
                    ],
                );
            }
            Instruction::Binary {
                sz,
                op: BinaryOperator::Imul,
                rhs,
                dst,
            } if dst.is_memory_operand() => {
                let sz = *sz;
                let rhs = rhs.clone();
                let dst = dst.clone();

                instructions.splice(
                    i..=i,
                    [
                        Instruction::Mov {
                            sz,
                            src: dst.clone(),
                            dst: Operand::Register(Reg::R11),
                        },
                        Instruction::Binary {
                            sz,
                            op: BinaryOperator::Imul,
                            rhs,
                            dst: Operand::Register(Reg::R11),
                        },
                        Instruction::Mov {
                            sz,
                            src: Operand::Register(Reg::R11),
                            dst,
                        },
                    ],
                );
            }
            Instruction::Binary { sz, op, rhs, dst }
                if matches!(
                    op,
                    BinaryOperator::Shl | BinaryOperator::Shr | BinaryOperator::Sar
                ) && !matches!(rhs, Operand::Imm(_) | Operand::Register(Reg::CX)) =>
            {
                let sz = *sz;
                let rhs = rhs.clone();
                let dst = dst.clone();
                let op = *op;

                instructions.splice(
                    i..=i,
                    [
                        Instruction::Mov {
                            sz,
                            src: rhs,
                            dst: Operand::Register(Reg::CX),
                        },
                        Instruction::Binary {
                            sz,
                            op,
                            rhs: Operand::Register(Reg::CX),
                            dst,
                        },
                    ],
                );
            }
            Instruction::Cmp { sz, rhs, lhs }
                if *sz == Size::Double && !matches!(lhs, Operand::Register(_)) =>
            {
                let sz = *sz;
                let rhs = rhs.clone();
                let lhs = lhs.clone();

                instructions.splice(
                    i..=i,
                    [
                        Instruction::Mov {
                            sz,
                            src: lhs,
                            dst: Operand::Register(Reg::XMM15),
                        },
                        Instruction::Cmp {
                            sz,
                            rhs,
                            lhs: Operand::Register(Reg::XMM15),
                        },
                    ],
                );
            }
            Instruction::Cmp { sz, rhs, lhs }
                if *sz == Size::Quadword
                    && matches!(rhs, Operand::Imm(_))
                    && !fits_sign_extended_imm32(rhs) =>
            {
                let sz = *sz;
                let rhs = rhs.clone();
                let lhs = lhs.clone();

                instructions.splice(
                    i..=i,
                    [
                        Instruction::Mov {
                            sz,
                            src: rhs,
                            dst: Operand::Register(Reg::R10),
                        },
                        Instruction::Cmp {
                            sz,
                            rhs: Operand::Register(Reg::R10),
                            lhs,
                        },
                    ],
                );
            }
            Instruction::Cmp { sz, rhs, lhs }
                if (rhs.is_memory_operand() && lhs.is_memory_operand())
                    || matches!(lhs, Operand::Imm(_)) =>
            {
                let sz = *sz;
                let rhs = rhs.clone();
                let lhs = lhs.clone();

                if let Operand::Imm(_) = lhs {
                    instructions.splice(
                        i..=i,
                        [
                            Instruction::Mov {
                                sz,
                                src: lhs,
                                dst: Operand::Register(Reg::R11),
                            },
                            Instruction::Cmp {
                                sz,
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
                                sz,
                                src: rhs,
                                dst: Operand::Register(Reg::R10),
                            },
                            Instruction::Cmp {
                                sz,
                                rhs: Operand::Register(Reg::R10),
                                lhs,
                            },
                        ],
                    );
                }
            }
            Instruction::Push(src)
                if matches!(src, Operand::Imm(_)) && !fits_sign_extended_imm32(src) =>
            {
                let src = src.clone();

                instructions.splice(
                    i..=i,
                    [
                        Instruction::Mov {
                            sz: Size::Quadword,
                            src,
                            dst: Operand::Register(Reg::R10),
                        },
                        Instruction::Push(Operand::Register(Reg::R10)),
                    ],
                );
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
        // NOTE: Default to arithmetic right shift.
        ast::BinaryOperator::ShiftRight => Some(BinaryOperator::Sar),
        _ => None,
    }
}
