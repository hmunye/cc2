//! Code Emission (_gas-x86-64-linux_)
//!
//! Compiler pass that emits _gas-x86-64-linux_ textual assembly from a x86-64
//! machine intermediate representation (_MIR_).

use std::io::{self, BufWriter, Write};

use crate::Context;
use crate::compiler::targets::x86_64::{self, MIR};

/// Emits _gas-x86-64-linux_ textual assembly from a x86-64 machine intermediate
/// representation (_MIR_) to `writer`.
///
/// # Errors
///
/// Returns an error if the textual assembly could not be written to `writer`.
pub fn emit_assembly(ctx: &Context<'_>, mir: &MIR<'_>, writer: Box<dyn Write>) -> io::Result<()> {
    let mut writer = BufWriter::new(writer);

    writeln!(
        &mut writer,
        "\t.file\t\"{}\"\n\t.text",
        ctx.in_path.display()
    )?;

    let f = &mir.program;

    // `.globl` exports the function symbol. `.type` identifies the symbol as a
    // function in the _ELF_ symbol table.
    writeln!(
        &mut writer,
        "\t.globl\t{label}\n\t.type\t{label}, @function\n{label}:",
        label = f.label
    )?;

    emit_asm_function(f, &mut writer)?;

    // `.size` records the function's size in bytes in the _ELF_ symbol table.
    writeln!(&mut writer, "\t.size\t{label}, .-{label}", label = f.label)?;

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
    // writeln!(writer, "\tpushq\t%rbp\n\tmovq\t%rsp, %rbp")?;

    for inst in &f.instructions {
        writeln!(writer, "\t{}", emit_asm_instruction(inst))?;
    }

    Ok(())
}

/// Returns the textual assembly representation of a x86-64 _MIR_ instruction.
fn emit_asm_instruction(instruction: &x86_64::Instruction) -> String {
    match instruction {
        x86_64::Instruction::Mov { src, dst } => {
            format!(
                "movl\t{}, {}",
                emit_asm_operand(*src, 4, false),
                emit_asm_operand(*dst, 4, false)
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
        // x86_64::Instruction::Ret => "movq\t%rbp, %rsp\n\tpopq\t%rbp\n\tret".into(),
        x86_64::Instruction::Ret => "ret".into(),
    }
}

/// Returns the textual assembly representation of a x86-64 _MIR_ operand.
///
/// `size` determines register width in bytes. `use_high_byte` selects the
/// high-byte register variant when applicable.
fn emit_asm_operand(op: x86_64::Operand, size: u8, use_high_byte: bool) -> String {
    match op {
        x86_64::Operand::Imm32(i) => format!("${i}"),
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
        },
    }
}
