//! Intermediate Representation
//!
//! Compiler pass that lowers an abstract syntax tree (_AST_) into intermediate
//! representation (_IR_).

use std::borrow::Cow;
use std::{fmt, mem};

use crate::compiler::frontend::{
    ast::{self, UnaryOperator},
    types::ConstantValue,
};

/// Intermediate Representation (_IR_).
#[derive(Debug)]
pub struct IR<'a> {
    pub program: Function<'a>,
}

impl fmt::Display for IR<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Program")?;
        writeln!(f, "{:4}{}", "", self.program)
    }
}

/// _IR_ function.
#[derive(Debug)]
pub struct Function<'a> {
    pub ident: &'a str,
    pub body: Vec<Instruction<'a>>,
}

impl fmt::Display for Function<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let params = "void";

        writeln!(f, "Fn {:?}({params})", self.ident)?;

        for inst in &self.body {
            writeln!(f, "{:8}{inst}", "")?;
        }

        Ok(())
    }
}

/// _IR_ instruction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Instruction<'a> {
    Return(Value<'a>),
    Unary {
        op: UnaryOperator,
        src: Value<'a>,
        dst: Value<'a>,
    },
}

impl fmt::Display for Instruction<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Instruction::Return(v) => write!(f, "{:<17}{}", "Return", v),
            Instruction::Unary { op, src, dst } => {
                let src_str = format!("{src}");
                let len = src_str.len();

                let max_width: usize = 32;
                let width = max_width.saturating_sub(len);

                write!(
                    f,
                    "{:<17}{src_str} {:>width$}  {dst}",
                    format!("{op:?}"),
                    "->",
                    width = width
                )
            }
        }
    }
}

/// _IR_ value.
#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub enum Value<'a> {
    Constant(ConstantValue),
    Var { ident: Cow<'a, str> },
}

impl fmt::Display for Value<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Value::Constant(i) => write!(f, "{i}"),
            Value::Var { ident } => write!(f, "{ident:?}"),
        }
    }
}

/// Helper for lowering nested _AST_ expressions into three-address code
/// (_TAC_).
#[derive(Debug, Default)]
struct TACBuilder<'a> {
    instructions: Vec<Instruction<'a>>,
    tmp_count: usize,
    fn_ident: &'a str,
}

impl TACBuilder<'_> {
    /// Generates a unique temporary variable identifier.
    fn new_tmp(&mut self) -> String {
        // The `.` separator prevents collisions with user-defined identifiers.
        let ident = format!("{}.tmp.{}", self.fn_ident, self.tmp_count);
        self.tmp_count += 1;

        ident
    }
}

/// Generates an intermediate representation (_IR_) from an abstract syntax tree
/// (_AST_).
///
/// # Panics
///
/// Panics if the _AST_ is malformed.
#[must_use]
pub fn generate_ir<'a>(ast: &'a ast::AST<'_>) -> IR<'a> {
    let mut builder = TACBuilder::default();

    IR {
        program: generate_ir_function(&ast.program, &mut builder),
    }
}

/// Generates an _IR_ function from an _AST_ function.
fn generate_ir_function<'a>(
    f: &'a ast::Function<'_>,
    builder: &mut TACBuilder<'a>,
) -> Function<'a> {
    fn process_statement<'a>(stmt: &'a ast::Statement, builder: &mut TACBuilder<'a>) {
        match stmt {
            ast::Statement::Return(expr) => {
                let val = generate_ir_value(expr, builder);
                builder.instructions.push(Instruction::Return(val));
            }
        }
    }

    let ident = f.ident.0.as_str();
    let body = &f.body;

    process_statement(body, builder);

    // _C17_ 5.1.2.2.3 (Program termination)
    //
    // "For the `main` function only, reaching the closing `}` implicitly
    // returns 0."
    //
    // _C17_ 6.9.1 (Function definitions)
    //
    // "Unless otherwise specified, if the `}` that terminates a function is
    // reached, and the value of the function call is used by the caller, the
    // behavior is undefined."
    //
    // Appending `Instruction::Return` handles both cases where the return value
    // is used by the caller or ignored. This makes the implicit return explicit
    // in the IR; unreachable code elimination can remove it when enabled.
    builder
        .instructions
        .push(Instruction::Return(Value::Constant(ConstantValue::Int(0))));

    Function {
        body: mem::take(&mut builder.instructions),
        ident,
    }
}

/// Generates an _IR_ value from an _AST_ expression.
fn generate_ir_value<'a>(expr: &'a ast::Expression, builder: &mut TACBuilder<'a>) -> Value<'a> {
    match expr {
        ast::Expression::Constant(v) => Value::Constant(*v),
        ast::Expression::Unary { op, expr, .. } => {
            let tmp_ident = builder.new_tmp();
            let src = generate_ir_value(expr, builder);

            let dst = Value::Var {
                ident: Cow::Owned(tmp_ident),
            };

            builder.instructions.push(Instruction::Unary {
                op: *op,
                src,
                dst: dst.clone(),
            });

            dst
        }
        ast::Expression::Binary { .. } => todo!(),
    }
}
