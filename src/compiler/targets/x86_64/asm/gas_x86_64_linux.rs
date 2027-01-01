//! Code Emission (_gas-x86-64-linux_)
//!
//! Compiler pass that emits _gas-x86-64-linux_ textual assembly from a x86-64
//! machine intermediate representation (_MIR_).

use std::borrow::Cow;
use std::collections::HashSet;
use std::io::{self, BufWriter, Write};

use crate::Context;
use crate::compiler::frontend::parser::semantics::StaticInit;
use crate::compiler::targets::x86_64::{self, BinaryOperator, MIRx86, UnaryOperator};

/// Emits _gas-x86-64-linux_ textual assembly from a x86-64 machine intermediate
/// representation (_MIR_) to `writer`.
///
/// # Errors
///
/// Returns an error if the textual assembly could not be written to `writer`.
pub fn emit_assembly(
    ctx: &Context<'_>,
    mir: &MIRx86<'_>,
    writer: Box<dyn Write>,
) -> io::Result<()> {
    let mut writer = BufWriter::new(writer);

    writeln!(
        &mut writer,
        "\t.file\t\"{}\"\n\t.text",
        ctx.in_path.display()
    )?;

    // Track last emitted _ELF_ section.
    let mut curr_section = ".text";

    for item in &mir.program {
        match item {
            x86_64::Item::Fn(f) => {
                let section_emit = if curr_section == ".text" {
                    ""
                } else {
                    curr_section = ".text";
                    "\t.text\n"
                };

                let emit_global = if f.is_global {
                    // `.globl` exports the function symbol.
                    Cow::Owned(format!("\t.globl\t{}\n", f.label))
                } else {
                    Cow::Borrowed("")
                };

                // `.type` identifies the symbol as a function in the _ELF_
                // symbol table.
                writeln!(
                    &mut writer,
                    "{section_emit}{emit_global}\t.type\t{label}, @function\n{label}:",
                    label = f.label
                )?;

                emit_asm_function(f, &mir.fn_locals, &mut writer)?;

                // `.size` records the function's size in bytes in the _ELF_
                // symbol table.
                writeln!(&mut writer, "\t.size\t{label}, .-{label}", label = f.label)?;
            }
            x86_64::Item::Static {
                label,
                align,
                init,
                is_global,
                is_const,
            } => {
                let emit_global = if *is_global {
                    Cow::Owned(format!("\t.globl\t{label}\n"))
                } else {
                    Cow::Borrowed("")
                };

                let (size, directive) = match init {
                    StaticInit::Int(_) | StaticInit::UInt(_) => (4, ".long"),
                    StaticInit::Long(_) | StaticInit::ULong(_) | StaticInit::Double(_) => {
                        (8, ".quad")
                    }
                };

                if *is_const {
                    let section_emit = if curr_section == ".rodata" {
                        ""
                    } else {
                        curr_section = ".rodata";
                        "\t.section\t.rodata\n"
                    };

                    writeln!(
                        &mut writer,
                        "{emit_global}{section_emit}\t.align\t{align}\n\t.type\t{label}, @object\n\t.size\t{label}, {size}\n{label}:\n\t{directive}\t{init}",
                    )?;
                } else if init.as_c_long() == 0 {
                    if !is_global {
                        // Zero-initialized internal variables are emitted as
                        // common symbols.
                        //
                        // `.local` restricts visibility to the object file,
                        // while `.comm` reserves `size` bytes with the
                        // specified alignment.
                        writeln!(
                            &mut writer,
                            "\t.local\t{label}\n\t.comm\t{label},{size},{align}"
                        )?;
                    } else {
                        let section_emit = if curr_section == ".bss" {
                            ""
                        } else {
                            curr_section = ".bss";
                            "\t.bss\n"
                        };

                        // On macOS, `.align` specifies alignment as a power of
                        // two, whereas `.balign` specifies it in bytes. On
                        // Linux, both directives are interchangeable.
                        //
                        // `.size` records the object's size in bytes in the
                        // _ELF_ symbol table.
                        writeln!(
                            &mut writer,
                            "{emit_global}{section_emit}\t.align\t{align}\n\t.type\t{label}, @object\n\t.size\t{label}, {size}\n{label}:\n\t.zero\t{size}",
                        )?;
                    }
                } else {
                    let section_emit = if curr_section == ".data" {
                        ""
                    } else {
                        curr_section = ".data";
                        "\t.data\n"
                    };

                    writeln!(
                        &mut writer,
                        "{emit_global}{section_emit}\t.align\t{align}\n\t.type\t{label}, @object\n\t.size\t{label}, {size}\n{label}:\n\t{directive}\t{init}",
                    )?;
                }
            }
        }
    }

    // `.note.GNU-stack` marks the object file as not requiring an executable
    // stack (Linux).
    writeln!(
        &mut writer,
        "\t.ident\t\"cc2: {}\"\n\t.section\t.note.GNU-stack,\"\",@progbits",
        env!("CARGO_PKG_VERSION")
    )
}

/// Emit the textual assembly representation of a x86-64 _MIR_ function to
/// `writer`.
fn emit_asm_function(
    f: &x86_64::Function<'_>,
    fn_locals: &HashSet<&str>,
    writer: &mut BufWriter<Box<dyn Write>>,
) -> io::Result<()> {
    // Emit the function prologue:
    //
    // 1. Push the caller's base pointer (`%rbp`) onto the stack to preserve
    // the caller's stack frame.
    //
    // 2. Copy the current stack pointer (`%rsp`) into the base pointer (`%rbp`)
    // to establish the base of the callee's stack frame.
    //
    writeln!(writer, "\tpushq\t%rbp\n\tmovq\t%rsp, %rbp")?;

    for inst in &f.instructions {
        if let x86_64::Instruction::Label(label) = inst {
            writeln!(writer, ".L{label}:")?;
            continue;
        }

        writeln!(writer, "\t{}", emit_asm_instruction(inst, fn_locals))?;
    }

    Ok(())
}

/// Returns the textual assembly representation of a x86-64 _MIR_ instruction.
fn emit_asm_instruction(
    instruction: &x86_64::Instruction<'_>,
    fn_locals: &HashSet<&str>,
) -> String {
    /// Returns the operand size in bytes and the corresponding assembly suffix.
    const fn size_and_suffix(sz: x86_64::Size) -> (u8, &'static str) {
        match sz {
            x86_64::Size::Longword => (4, "l"),
            x86_64::Size::Quadword => (8, "q"),
            x86_64::Size::Double => (8, "sd"),
        }
    }

    match instruction {
        x86_64::Instruction::Mov { sz, src, dst } => {
            let (size, suffix) = size_and_suffix(*sz);

            format!(
                "mov{suffix}\t{}, {}",
                emit_asm_operand(src, size, false),
                emit_asm_operand(dst, size, false)
            )
        }
        x86_64::Instruction::MovSx { src, dst } => format!(
            "movslq\t{}, {}",
            emit_asm_operand(src, 4, false),
            emit_asm_operand(dst, 8, false)
        ),
        x86_64::Instruction::Cvttsd2si { sz, src, dst } => {
            let (size, suffix) = size_and_suffix(*sz);

            format!(
                "cvttsd2si{suffix}\t{}, {}",
                emit_asm_operand(src, size, false),
                emit_asm_operand(dst, size, false)
            )
        }
        x86_64::Instruction::Cvtsi2sd { sz, src, dst } => {
            let (size, suffix) = size_and_suffix(*sz);

            format!(
                "cvtsi2sd{suffix}\t{}, {}",
                emit_asm_operand(src, size, false),
                emit_asm_operand(dst, size, false)
            )
        }
        x86_64::Instruction::Unary { sz, op, dst } => {
            let (size, suffix) = size_and_suffix(*sz);

            match op {
                UnaryOperator::Neg => {
                    format!("neg{suffix}\t{}", emit_asm_operand(dst, size, false))
                }
                UnaryOperator::Not => {
                    format!("not{suffix}\t{}", emit_asm_operand(dst, size, false))
                }
            }
        }
        x86_64::Instruction::Binary { sz, op, rhs, dst } => {
            let (size, suffix) = size_and_suffix(*sz);

            let mut mnemonic = match op {
                BinaryOperator::Add => "add",
                BinaryOperator::Sub => "sub",
                BinaryOperator::Imul => "imul",
                BinaryOperator::DivDouble => "div",
                BinaryOperator::And => "and",
                BinaryOperator::Or => "or",
                BinaryOperator::Xor => "xor",
                BinaryOperator::Shl => "shl",
                BinaryOperator::Shr => "shr",
                BinaryOperator::Sar => "sar",
            };

            let rhs_size = if matches!(
                op,
                BinaryOperator::Shl | BinaryOperator::Shr | BinaryOperator::Sar
            ) {
                1
            } else {
                size
            };

            if x86_64::Size::Double == *sz && BinaryOperator::Imul == *op {
                mnemonic = "mul";
            }

            let mnemonic = if x86_64::Size::Double == *sz && BinaryOperator::Xor == *op {
                "xorpd".into()
            } else {
                format!("{mnemonic}{suffix}")
            };

            format!(
                "{mnemonic}\t{}, {}",
                emit_asm_operand(rhs, rhs_size, false),
                emit_asm_operand(dst, size, false)
            )
        }
        x86_64::Instruction::Cmp { sz, rhs, lhs } => {
            let (size, suffix) = size_and_suffix(*sz);

            let mnemonic = if x86_64::Size::Double == *sz {
                "ucomi"
            } else {
                "cmp"
            };

            format!(
                "{mnemonic}{suffix}\t{}, {}",
                emit_asm_operand(rhs, size, false),
                emit_asm_operand(lhs, size, false)
            )
        }
        x86_64::Instruction::Idiv { sz, divisor } | x86_64::Instruction::Div { sz, divisor } => {
            let (size, suffix) = size_and_suffix(*sz);

            let mnemonic = if let x86_64::Instruction::Idiv { .. } = instruction {
                "idiv"
            } else {
                "div"
            };

            format!(
                "{mnemonic}{suffix}\t{}",
                emit_asm_operand(divisor, size, false)
            )
        }
        x86_64::Instruction::Cdq(sz) => match sz {
            x86_64::Size::Longword => "cdq".into(),
            x86_64::Size::Quadword => "cqo".into(),
            x86_64::Size::Double => unreachable!(),
        },
        x86_64::Instruction::Jmp(label) => format!("jmp\t.L{label}"),
        x86_64::Instruction::JmpC { code, target } => format!("j{code}\t.L{target}"),
        x86_64::Instruction::SetC { code, dst } => {
            format!("set{code}\t{}", emit_asm_operand(dst, 1, false))
        }
        x86_64::Instruction::Push(src) => format!("pushq\t{}", emit_asm_operand(src, 8, false)),
        // On macOS, function symbols are prefixed with an underscore
        // (e.g., `call _puts`).
        //
        // On Linux, calls to functions defined outside the current translation
        // unit use the `@PLT` suffix to reference the Procedure Linkage Table
        // in ELF binaries (e.g., `call puts@PLT`).
        //
        // The `call` instruction pushes the return address (the address of the
        // next instruction) onto the stack, then updates `%rip` with the target
        // address specified by the instruction operand.
        x86_64::Instruction::Call(label) => {
            format!(
                "call\t{label}{}",
                if fn_locals.contains(label) {
                    ""
                } else {
                    "@PLT"
                }
            )
        }
        // Emit the function epilogue:
        //
        // 1. Restore `%rsp` from `%rbp`, dismantling the current stack frame.
        //
        // 2. Restore the caller's base pointer by popping the saved `%rbp`
        // from the stack.
        //
        // 3. Return control to the caller by popping the return address from
        // the stack into `%rip`.
        //
        x86_64::Instruction::Ret => "movq\t%rbp, %rsp\n\tpopq\t%rbp\n\tret".into(),
        x86_64::Instruction::MovZx { .. } => {
            panic!("zero-extension should have been lowered to mov instruction(s)")
        }
        x86_64::Instruction::Label(_) => {
            panic!("labels should not be emitted to textual assembly in this function")
        }
    }
}

/// Returns the textual assembly representation of a x86-64 _MIR_ operand.
///
/// `size` determines register width in bytes. `use_high_byte` selects the
/// high-byte register variant when applicable.
fn emit_asm_operand(op: &x86_64::Operand<'_>, size: u8, use_high_byte: bool) -> String {
    match op {
        x86_64::Operand::Imm(i) => format!("${i}"),
        x86_64::Operand::Register(r) => match r {
            x86_64::Reg::AX => match size {
                1 => {
                    if use_high_byte {
                        "%ah"
                    } else {
                        "%al"
                    }
                }
                2 => "%ax",
                4 => "%eax",
                8 => "%rax",
                _ => panic!("invalid register size for AX: '{size}'"),
            }
            .to_string(),
            x86_64::Reg::CX => match size {
                1 => {
                    if use_high_byte {
                        "%ch"
                    } else {
                        "%cl"
                    }
                }
                2 => "%cx",
                4 => "%ecx",
                8 => "%rcx",
                _ => panic!("invalid register size for CX: '{size}'"),
            }
            .to_string(),
            x86_64::Reg::DX => match size {
                1 => {
                    if use_high_byte {
                        "%dh"
                    } else {
                        "%dl"
                    }
                }
                2 => "%dx",
                4 => "%edx",
                8 => "%rdx",
                _ => panic!("invalid register size for DX: '{size}'"),
            }
            .to_string(),
            x86_64::Reg::DI => match size {
                1 => "%dil",
                2 => "%di",
                4 => "%edi",
                8 => "%rdi",
                _ => panic!("invalid register size for DI: '{size}'"),
            }
            .to_string(),
            x86_64::Reg::SI => match size {
                1 => "%sil",
                2 => "%si",
                4 => "%esi",
                8 => "%rsi",
                _ => panic!("invalid register size for SI: '{size}'"),
            }
            .to_string(),
            x86_64::Reg::R8 => match size {
                1 => "%r8b",
                2 => "%r8w",
                4 => "%r8d",
                8 => "%r8",
                _ => panic!("invalid register size for R8: '{size}'"),
            }
            .to_string(),
            x86_64::Reg::R9 => match size {
                1 => "%r9b",
                2 => "%r9w",
                4 => "%r9d",
                8 => "%r9",
                _ => panic!("invalid register size for R9: '{size}'"),
            }
            .to_string(),
            x86_64::Reg::R10 => match size {
                1 => "%r10b",
                2 => "%r10w",
                4 => "%r10d",
                8 => "%r10",
                _ => panic!("invalid register size for R10: '{size}'"),
            }
            .to_string(),
            x86_64::Reg::R11 => match size {
                1 => "%r11b",
                2 => "%r11w",
                4 => "%r11d",
                8 => "%r11",
                _ => panic!("invalid register size for R11: '{size}'"),
            }
            .to_string(),
            x86_64::Reg::XMM0 => "%xmm0".to_string(),
            x86_64::Reg::XMM1 => "%xmm1".to_string(),
            x86_64::Reg::XMM2 => "%xmm2".to_string(),
            x86_64::Reg::XMM3 => "%xmm3".to_string(),
            x86_64::Reg::XMM4 => "%xmm4".to_string(),
            x86_64::Reg::XMM5 => "%xmm5".to_string(),
            x86_64::Reg::XMM6 => "%xmm6".to_string(),
            x86_64::Reg::XMM7 => "%xmm7".to_string(),
            x86_64::Reg::XMM8 => "%xmm8".to_string(),
            x86_64::Reg::XMM9 => "%xmm9".to_string(),
            x86_64::Reg::XMM10 => "%xmm10".to_string(),
            x86_64::Reg::XMM11 => "%xmm11".to_string(),
            x86_64::Reg::XMM12 => "%xmm12".to_string(),
            x86_64::Reg::XMM13 => "%xmm13".to_string(),
            x86_64::Reg::XMM14 => "%xmm14".to_string(),
            x86_64::Reg::XMM15 => "%xmm15".to_string(),
            x86_64::Reg::SP => match size {
                // NOTE: Requires a REX prefix in 64-bit mode, which is emitted
                // by the assembler.
                1 => "%spl",

                2 => "%sp",
                4 => "%esp",
                8 => "%rsp",
                _ => panic!("invalid register size for SP: '{size}'"),
            }
            .to_string(),
        },
        x86_64::Operand::Stack(i) => format!("{i}(%rbp)"),
        x86_64::Operand::Data(sym) => format!("{sym}(%rip)"),
        x86_64::Operand::Symbol { .. } => {
            panic!("pseudoregisters should not be emitted to textual assembly")
        }
    }
}
