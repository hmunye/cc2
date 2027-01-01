//! Intermediate Representation
//!
//! Compiler pass that lowers an abstract syntax tree (_AST_) into intermediate
//! representation (_IR_).

use std::borrow::Cow;
use std::{fmt, mem};

use crate::compiler::frontend::ast::{self, BinaryOperator, StorageClass, UnaryOperator};
use crate::compiler::frontend::parser::SymbolTable;
use crate::compiler::frontend::parser::semantics::{
    Linkage, StaticInit, StorageDuration, SymbolInfo, SymbolState,
};
use crate::compiler::frontend::types::{ConstantValue, Type};

/// Intermediate Representation (_IR_).
#[derive(Debug)]
pub struct IR<'a> {
    pub program: Vec<Item<'a>>,
}

impl fmt::Display for IR<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Program")?;

        for item in &self.program {
            writeln!(f, "{:4}{item}", "")?;
        }

        Ok(())
    }
}

/// _IR_ top-level construct.
#[derive(Debug)]
pub enum Item<'a> {
    Fn(Function<'a>),
    Static {
        ty: Type,
        ident: &'a str,
        init: StaticInit,
        is_global: bool,
    },
}

impl fmt::Display for Item<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Item::Fn(func) => write!(f, "{func}"),
            Item::Static {
                ty,
                ident,
                init,
                is_global,
            } => write!(
                f,
                "Static ({}) {ty} {ident:?} = {init}",
                if *is_global { "G" } else { "L" }
            ),
        }
    }
}

/// _IR_ function.
#[derive(Debug)]
pub struct Function<'a> {
    pub ident: &'a str,
    pub params: Vec<&'a str>,
    pub body: Vec<Instruction<'a>>,
    pub is_global: bool,
}

impl fmt::Display for Function<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let params = self.params.join(", ");

        writeln!(
            f,
            "Fn ({}) {:?}({params})",
            if self.is_global { "G" } else { "L" },
            self.ident
        )?;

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
    SignExtend {
        src: Value<'a>,
        dst: Value<'a>,
    },
    Truncate {
        src: Value<'a>,
        dst: Value<'a>,
    },
    ZeroExtend {
        src: Value<'a>,
        dst: Value<'a>,
    },
    DoubleToInt {
        src: Value<'a>,
        dst: Value<'a>,
    },
    DoubleToUnsigned {
        src: Value<'a>,
        dst: Value<'a>,
    },
    IntToDouble {
        src: Value<'a>,
        dst: Value<'a>,
    },
    UnsignedToDouble {
        src: Value<'a>,
        dst: Value<'a>,
    },
    Unary {
        op: UnaryOperator,
        src: Value<'a>,
        dst: Value<'a>,
    },
    Binary {
        op: BinaryOperator,
        lhs: Value<'a>,
        rhs: Value<'a>,
        dst: Value<'a>,
    },
    Copy {
        src: Value<'a>,
        dst: Value<'a>,
    },
    Jump(String),
    JumpIfZero {
        cond: Value<'a>,
        target: String,
    },
    JumpIfNotZero {
        cond: Value<'a>,
        target: String,
    },
    Label(String),
    FnCall {
        ident: &'a str,
        args: Vec<Value<'a>>,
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
            Instruction::Binary { op, lhs, rhs, dst } => {
                let lhs_str = format!("{lhs}");
                let rhs_str = format!("{rhs}");

                let len = lhs_str.len() + rhs_str.len();

                let max_width: usize = 30;
                let width = max_width.saturating_sub(len);

                write!(
                    f,
                    "{:<17}{lhs_str}, {rhs_str} {:>width$}  {dst}",
                    format!("{op:?}"),
                    "->",
                    width = width
                )
            }
            Instruction::Copy { src, dst }
            | Instruction::SignExtend { src, dst }
            | Instruction::Truncate { src, dst }
            | Instruction::ZeroExtend { src, dst }
            | Instruction::DoubleToInt { src, dst }
            | Instruction::DoubleToUnsigned { src, dst }
            | Instruction::IntToDouble { src, dst }
            | Instruction::UnsignedToDouble { src, dst } => {
                let src_str = format!("{src}");
                let len = src_str.len();

                let max_width: usize = 32;
                let width = max_width.saturating_sub(len);

                let inst = match self {
                    Instruction::Copy { .. } => "Copy",
                    Instruction::SignExtend { .. } => "SignExtend",
                    Instruction::Truncate { .. } => "Truncate",
                    Instruction::ZeroExtend { .. } => "ZeroExtend",
                    Instruction::DoubleToInt { .. } => "DoubleToInt",
                    Instruction::DoubleToUnsigned { .. } => "DoubleToUnsigned",
                    Instruction::IntToDouble { .. } => "IntToDouble",
                    Instruction::UnsignedToDouble { .. } => "UnsignedToDouble",
                    _ => unreachable!(),
                };

                write!(
                    f,
                    "{:<17}{src_str} {:>width$}  {dst}",
                    inst,
                    "->",
                    width = width
                )
            }
            Instruction::Jump(target) => write!(f, "{:<17}{:?}", "Jump", target),
            Instruction::JumpIfZero { cond, target }
            | Instruction::JumpIfNotZero { cond, target } => {
                let cond_str = format!("{cond}");
                let len = cond_str.len();

                let max_width: usize = 32;
                let width = max_width.saturating_sub(len);

                let inst = match self {
                    Instruction::JumpIfZero { .. } => "JumpIfZero",
                    Instruction::JumpIfNotZero { .. } => "JumpIfNotZero",
                    _ => unreachable!(),
                };

                write!(
                    f,
                    "{:<17}{cond_str} {:>width$}  {target:?}",
                    inst,
                    "->",
                    width = width
                )
            }
            Instruction::Label(label) => write!(f, "{:<17}{:?}", "Label", label),
            Instruction::FnCall { ident, args, dst } => {
                let len = ident.len();

                let max_width: usize = 32;
                let width = max_width.saturating_sub(len + 2);

                let args_str = args
                    .iter()
                    .map(|a| format!("{a}"))
                    .collect::<Vec<_>>()
                    .join(", ");

                write!(
                    f,
                    "{:<17}{ident:?} {:>width$}  {dst}  args: ({args_str})",
                    "FnCall",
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
    label_count: usize,
    fn_ident: &'a str,
    statics: Vec<&'a str>,
}

impl<'a> TACBuilder<'a> {
    /// Generates a new _IR_ variable with the given type, recording it in the
    /// provided symbol table.
    fn new_var<'b>(&mut self, ty: Type, table: &mut SymbolTable) -> Value<'b> {
        let tmp = self.new_tmp();
        let dst = Value::Var {
            ident: Cow::Owned(tmp.clone()),
        };

        table.insert(
            tmp,
            SymbolInfo {
                state: SymbolState::Declared,
                linkage: None,
                ty,
                duration: None,
                is_emitted: true,
            },
        );

        dst
    }

    /// Generates a unique temporary variable identifier.
    fn new_tmp(&mut self) -> String {
        // The `.` separator prevents collisions with user-defined identifiers.
        let ident = format!("{}.tmp.{}", self.fn_ident, self.tmp_count);
        self.tmp_count += 1;

        ident
    }

    /// Generates a unique label identifier, appending `suffix`.
    fn new_label(&mut self, suffix: &str) -> String {
        // The `.` separator prevents collisions with user-defined labels.
        let label = format!("{}.lbl.{}.{suffix}", self.fn_ident, self.label_count);
        self.label_count += 1;

        label
    }

    const fn reset(&mut self, ident: &'a str) {
        // NOTE: `ident` alone ensures the uniqueness of each generated
        // temporary and label, counts can be reset.
        self.tmp_count = 0;
        self.label_count = 0;

        self.fn_ident = ident;
    }
}

/// Generates an intermediate representation (_IR_) from an abstract syntax tree
/// (_AST_).
///
/// # Panics
///
/// Panics if the _AST_ is malformed.
pub fn generate_ir<'a>(ast: &'a ast::AST<'_>, table: &mut SymbolTable) -> IR<'a> {
    let mut program = vec![];
    let mut builder = TACBuilder::default();

    for decl in &ast.program {
        match decl {
            ast::Declaration::Var {
                ident: (ident, _), ..
            } => {
                let info = table.get_mut(ident).expect(
                    "semantic analysis guarantees that the identifier is in the symbol table",
                );

                if info.is_emitted {
                    continue;
                }

                info.is_emitted = true;

                let init = match info.state {
                    SymbolState::Initialized(i) => {
                        let init = i.convert_to(&info.ty);
                        info.state = SymbolState::Initialized(init);
                        init
                    }
                    SymbolState::Tentative => match info.ty {
                        Type::Int => StaticInit::Int(0),
                        Type::Long => StaticInit::Long(0),
                        Type::UInt => StaticInit::UInt(0),
                        Type::ULong => StaticInit::ULong(0),
                        Type::Double => StaticInit::Double(0.0),
                        Type::Fn { .. } => unreachable!(),
                    },
                    // `extern` declaration at file-scope.
                    _ => continue,
                };

                program.push(Item::Static {
                    ty: info.ty.clone(),
                    ident,
                    init,
                    is_global: info.linkage == Some(Linkage::External),
                });
            }
            ast::Declaration::Fn(f) => {
                if f.body.is_some() {
                    builder.reset(&f.ident.0);
                    program.push(Item::Fn(generate_ir_function(f, &mut builder, table)));
                }
            }
        }
    }

    program.reserve(builder.statics.len());

    for ident in builder.statics {
        let info = table
            .get_mut(ident)
            .expect("semantic analysis guarantees that the identifier is in the symbol table");

        let init = match info.state {
            SymbolState::Initialized(i) => {
                let init = i.convert_to(&info.ty);
                info.state = SymbolState::Initialized(init);
                init
            }
            SymbolState::Defined => match info.ty {
                Type::Int => StaticInit::Int(0),
                Type::Long => StaticInit::Long(0),
                Type::UInt => StaticInit::UInt(0),
                Type::ULong => StaticInit::ULong(0),
                Type::Double => StaticInit::Double(0.0),
                Type::Fn { .. } => unreachable!(),
            },
            _ => panic!("block-scope static declarations should be defined"),
        };

        program.push(Item::Static {
            ty: info.ty.clone(),
            ident,
            init,
            is_global: false,
        });
    }

    IR { program }
}

/// Generates an _IR_ function from an _AST_ function.
fn generate_ir_function<'a>(
    f: &'a ast::Function<'_>,
    builder: &mut TACBuilder<'a>,
    table: &mut SymbolTable,
) -> Function<'a> {
    fn process_block<'a>(
        block: &'a ast::Block<'_>,
        builder: &mut TACBuilder<'a>,
        table: &mut SymbolTable,
    ) {
        for item in &block.items {
            match item {
                ast::BlockItem::Stmt(stmt) => process_statement(stmt, builder, table),
                ast::BlockItem::Decl(decl) => process_declaration(decl, builder, table),
            }
        }
    }

    fn process_statement<'a>(
        stmt: &'a ast::Statement<'_>,
        builder: &mut TACBuilder<'a>,
        table: &mut SymbolTable,
    ) {
        match stmt {
            ast::Statement::Return(expr) => {
                let val = generate_ir_value(expr, builder, table);
                builder.instructions.push(Instruction::Return(val));
            }
            ast::Statement::Expression(expr) => {
                let _ = generate_ir_value(expr, builder, table);
            }
            ast::Statement::If {
                cond,
                then,
                opt_else,
            } => {
                let cond = generate_ir_value(cond, builder, table);
                let e_lbl = builder.new_label("if.end");

                if let Some(stmt) = opt_else {
                    let else_lbl = builder.new_label("else.end");

                    builder.instructions.push(Instruction::JumpIfZero {
                        cond,
                        target: else_lbl.clone(),
                    });

                    process_statement(then, builder, table);

                    builder.instructions.extend([
                        Instruction::Jump(e_lbl.clone()),
                        Instruction::Label(else_lbl),
                    ]);

                    process_statement(stmt, builder, table);
                } else {
                    builder.instructions.push(Instruction::JumpIfZero {
                        cond,
                        target: e_lbl.clone(),
                    });

                    process_statement(then, builder, table);
                }

                builder.instructions.push(Instruction::Label(e_lbl));
            }
            ast::Statement::Compound(block) => process_block(block, builder, table),
            ast::Statement::Label(label_stmt) => match label_stmt {
                ast::LabeledStatement::Label { label, stmt, .. }
                | ast::LabeledStatement::Case { label, stmt, .. }
                | ast::LabeledStatement::Default { label, stmt, .. } => {
                    builder.instructions.push(Instruction::Label(label.clone()));
                    process_statement(stmt, builder, table);
                }
            },
            ast::Statement::Goto { target, .. } => {
                builder.instructions.push(Instruction::Jump(target.clone()));
            }
            ast::Statement::Break { label, .. } => {
                builder
                    .instructions
                    .push(Instruction::Jump(format!("break_{label}")));
            }
            ast::Statement::Continue { label, .. } => {
                builder
                    .instructions
                    .push(Instruction::Jump(format!("cont_{label}")));
            }
            ast::Statement::Do { stmt, cond, label } => {
                let start_label = builder.new_label("do.start");
                let cont_label = format!("cont_{label}");
                let break_label = format!("break_{label}");

                builder
                    .instructions
                    .push(Instruction::Label(start_label.clone()));

                process_statement(stmt, builder, table);

                builder.instructions.push(Instruction::Label(cont_label));

                let cond = generate_ir_value(cond, builder, table);

                builder.instructions.extend([
                    Instruction::JumpIfNotZero {
                        cond,
                        target: start_label,
                    },
                    Instruction::Label(break_label),
                ]);
            }
            ast::Statement::While { cond, stmt, label } => {
                let cont_label = format!("cont_{label}");
                let break_label = format!("break_{label}");

                builder
                    .instructions
                    .push(Instruction::Label(cont_label.clone()));

                let cond = generate_ir_value(cond, builder, table);

                builder.instructions.push(Instruction::JumpIfZero {
                    cond,
                    target: break_label.clone(),
                });

                process_statement(stmt, builder, table);

                builder.instructions.extend([
                    Instruction::Jump(cont_label),
                    Instruction::Label(break_label),
                ]);
            }
            ast::Statement::For {
                init,
                cond,
                post,
                stmt,
                label,
            } => {
                match &**init {
                    ast::ForInit::Decl(decl) => process_declaration(decl, builder, table),
                    ast::ForInit::Expr(opt_expr) => {
                        if let Some(expr) = opt_expr {
                            let _ = generate_ir_value(expr, builder, table);
                        }
                    }
                }

                let start_label = builder.new_label("for.start");
                let cont_label = format!("cont_{label}");
                let break_label = format!("break_{label}");

                builder
                    .instructions
                    .push(Instruction::Label(start_label.clone()));

                // _C17_ 6.8.5.3
                //
                // "An omitted expression-2 is replaced by a nonzero constant."
                //
                // Can achieve the same semantics by not including the jump
                // instruction, since a nonzero constant would never equal zero.
                if let Some(cond) = cond {
                    let cond = generate_ir_value(cond, builder, table);

                    builder.instructions.push(Instruction::JumpIfZero {
                        cond,
                        target: break_label.clone(),
                    });
                }

                process_statement(stmt, builder, table);

                builder.instructions.push(Instruction::Label(cont_label));

                if let Some(post) = post {
                    let _ = generate_ir_value(post, builder, table);
                }

                builder.instructions.extend([
                    Instruction::Jump(start_label),
                    Instruction::Label(break_label),
                ]);
            }
            ast::Statement::Switch {
                cond,
                stmt,
                cases,
                default_label,
                switch_label,
                ..
            } => {
                let lhs = generate_ir_value(cond, builder, table);

                // Generate dispatch instructions only when the switch has at
                // least one `case` or `default` label.
                if !cases.is_empty() || default_label.is_some() {
                    let break_label = format!("break_{switch_label}");

                    for case in cases {
                        // Equality comparisons always produce type `int`,
                        // regardless of operand types.
                        let dst = builder.new_var(Type::Int, table);
                        let rhs = generate_ir_value(&case.expr, builder, table);

                        builder.instructions.extend([
                            Instruction::Binary {
                                op: BinaryOperator::Eq,
                                lhs: lhs.clone(),
                                rhs,
                                dst: dst.clone(),
                            },
                            Instruction::JumpIfNotZero {
                                cond: dst,
                                target: case.label.clone(),
                            },
                        ]);
                    }

                    if let Some(default_label) = default_label {
                        builder
                            .instructions
                            .push(Instruction::Jump(default_label.clone()));
                    } else {
                        builder
                            .instructions
                            .push(Instruction::Jump(break_label.clone()));
                    }

                    process_statement(stmt, builder, table);

                    builder.instructions.push(Instruction::Label(break_label));
                }
            }
            ast::Statement::Empty => {}
        }
    }

    fn process_declaration<'a>(
        decl: &'a ast::Declaration<'_>,
        builder: &mut TACBuilder<'a>,
        table: &mut SymbolTable,
    ) {
        if let ast::Declaration::Var {
            specs,
            ident: (ident, _),
            init,
        } = decl
        {
            if specs.storage == Some(StorageClass::Extern) {
                return;
            }

            let info = table
                .get(ident)
                .expect("semantic analysis guarantees that the identifier is in the symbol table");

            match info.duration {
                Some(StorageDuration::Static) => {
                    builder.statics.push(ident.as_str());
                }
                Some(StorageDuration::Automatic) => {
                    if let Some(init) = &init {
                        let val = generate_ir_value(init, builder, table);

                        builder.instructions.push(Instruction::Copy {
                            src: val,
                            dst: Value::Var {
                                ident: Cow::Borrowed(ident),
                            },
                        });
                    }
                }
                None => {
                    panic!("block-scope variables should have a storage duration");
                }
            }
        }
    }

    let ident = f.ident.0.as_str();
    let params = f
        .params
        .iter()
        .map(|param| param.ident.0.as_str())
        .collect::<Vec<_>>();

    let body = &f
        .body
        .as_ref()
        .expect("IR must not be generated for function declarations");

    process_block(body, builder, table);

    // _C17_ 5.1.2.2.3
    //
    // "For the `main` function only, reaching the closing `}` implicitly
    // returns 0."
    //
    // _C17_ 6.9.1
    //
    // "Unless otherwise specified, if the `}` that terminates a function is
    // reached, and the value of the function call is used by the caller, the
    // behavior is undefined."
    //
    // Appending `Instruction::Return` handles both cases where the return value
    // is used by the caller or ignored.
    builder
        .instructions
        .push(Instruction::Return(Value::Constant(ConstantValue::Int(0))));

    let info = table
        .get(ident)
        .expect("semantic analysis guarantees that the identifier is in the symbol table");

    Function {
        body: mem::take(&mut builder.instructions),
        ident,
        params,
        is_global: info.linkage == Some(Linkage::External),
    }
}

/// Generates an _IR_ value from an _AST_ expression.
fn generate_ir_value<'a>(
    expr: &'a ast::Expression<'_>,
    builder: &mut TACBuilder<'a>,
    table: &mut SymbolTable,
) -> Value<'a> {
    match expr {
        ast::Expression::Constant(v) => Value::Constant(*v),
        ast::Expression::Var {
            ident: (ident, _), ..
        } => Value::Var {
            ident: Cow::Borrowed(ident),
        },
        ast::Expression::Cast { ty, expr } => {
            let src = generate_ir_value(expr, builder, table);
            let expr_ty = expr.ty();

            if ty == &expr_ty {
                return src;
            }

            let dst = builder.new_var(ty.clone(), table);

            match (&expr_ty, ty) {
                (Type::Double, Type::Int | Type::Long) => {
                    builder.instructions.push(Instruction::DoubleToInt {
                        src,
                        dst: dst.clone(),
                    });
                }
                (Type::Double, Type::UInt | Type::ULong) => {
                    builder.instructions.push(Instruction::DoubleToUnsigned {
                        src,
                        dst: dst.clone(),
                    });
                }
                (Type::Int | Type::Long, Type::Double) => {
                    builder.instructions.push(Instruction::IntToDouble {
                        src,
                        dst: dst.clone(),
                    });
                }
                (Type::UInt | Type::ULong, Type::Double) => {
                    builder.instructions.push(Instruction::UnsignedToDouble {
                        src,
                        dst: dst.clone(),
                    });
                }
                _ => {
                    if ty.size() == expr_ty.size() {
                        builder.instructions.push(Instruction::Copy {
                            src,
                            dst: dst.clone(),
                        });
                    } else if ty.size() < expr_ty.size() {
                        builder.instructions.push(Instruction::Truncate {
                            src,
                            dst: dst.clone(),
                        });
                    } else if expr_ty.is_signed() {
                        builder.instructions.push(Instruction::SignExtend {
                            src,
                            dst: dst.clone(),
                        });
                    } else {
                        builder.instructions.push(Instruction::ZeroExtend {
                            src,
                            dst: dst.clone(),
                        });
                    }
                }
            }

            dst
        }
        ast::Expression::Unary {
            ty,
            op,
            expr,
            is_prefix,
            ..
        } => {
            let dst = builder.new_var(ty.clone(), table);
            let src = generate_ir_value(expr, builder, table);

            match op {
                UnaryOperator::Increment | UnaryOperator::Decrement => {
                    debug_assert!(matches!(src, Value::Var { .. }));

                    let op = match op {
                        UnaryOperator::Increment => BinaryOperator::Add,
                        UnaryOperator::Decrement => BinaryOperator::Subtract,
                        _ => unreachable!(
                            "only increment/decrement unary operators should reach this match arm"
                        ),
                    };

                    let tmp = builder.new_var(ty.clone(), table);

                    let value = match ty {
                        Type::Int => Value::Constant(ConstantValue::Int(1)),
                        Type::Long => Value::Constant(ConstantValue::Long(1)),
                        Type::UInt => Value::Constant(ConstantValue::UInt(1)),
                        Type::ULong => Value::Constant(ConstantValue::ULong(1)),
                        Type::Double => Value::Constant(ConstantValue::Double(1.0)),
                        Type::Fn { .. } => {
                            unreachable!("increment/decrement requires an arithmetic type")
                        }
                    };

                    if *is_prefix {
                        builder.instructions.extend([
                            Instruction::Binary {
                                op,
                                lhs: src.clone(),
                                rhs: value,
                                dst: tmp.clone(),
                            },
                            Instruction::Copy {
                                src: tmp,
                                dst: src.clone(),
                            },
                            // Updated value of `src` is moved to `dst`.
                            Instruction::Copy {
                                src,
                                dst: dst.clone(),
                            },
                        ]);
                    } else {
                        builder.instructions.extend([
                            Instruction::Binary {
                                op,
                                lhs: src.clone(),
                                rhs: value,
                                dst: tmp.clone(),
                            },
                            // Previous value of `src` is moved to `dst`.
                            Instruction::Copy {
                                src: src.clone(),
                                dst: dst.clone(),
                            },
                            Instruction::Copy { src: tmp, dst: src },
                        ]);
                    }
                }
                op => {
                    builder.instructions.push(Instruction::Unary {
                        op: *op,
                        src,
                        dst: dst.clone(),
                    });
                }
            }

            dst
        }
        ast::Expression::Binary {
            ty, op, lhs, rhs, ..
        } => {
            match op {
                ast::BinaryOperator::LogAnd | ast::BinaryOperator::LogOr => {
                    let dst = builder.new_var(ty.clone(), table);
                    let lhs = generate_ir_value(lhs, builder, table);

                    // Short-circuit `&&` when `lhs` evaluates to zero, skipping
                    // execution of the `rhs` instructions.
                    if matches!(op, ast::BinaryOperator::LogAnd) {
                        let f_lbl = builder.new_label("and.false");
                        let e_lbl = builder.new_label("and.end");

                        builder.instructions.push(Instruction::JumpIfZero {
                            cond: lhs,
                            target: f_lbl.clone(),
                        });

                        // Evaluate `rhs` iff `lhs` evaluates to non-zero.
                        let rhs = generate_ir_value(rhs, builder, table);

                        builder.instructions.extend([
                            Instruction::JumpIfZero {
                                cond: rhs,
                                target: f_lbl.clone(),
                            },
                            Instruction::Copy {
                                src: Value::Constant(ConstantValue::Int(1)),
                                dst: dst.clone(),
                            },
                            Instruction::Jump(e_lbl.clone()),
                            Instruction::Label(f_lbl),
                            Instruction::Copy {
                                src: Value::Constant(ConstantValue::Int(0)),
                                dst: dst.clone(),
                            },
                            Instruction::Label(e_lbl),
                        ]);
                    } else {
                        // Short-circuit `||` when `lhs` evaluates to non-zero,
                        // skipping execution of the `rhs` instructions.
                        let t_lbl = builder.new_label("or.true");
                        let e_lbl = builder.new_label("or.end");

                        builder.instructions.push(Instruction::JumpIfNotZero {
                            cond: lhs,
                            target: t_lbl.clone(),
                        });

                        // Evaluate `rhs` iff `lhs` evaluates to zero.
                        let rhs = generate_ir_value(rhs, builder, table);

                        builder.instructions.extend([
                            Instruction::JumpIfNotZero {
                                cond: rhs,
                                target: t_lbl.clone(),
                            },
                            Instruction::Copy {
                                src: Value::Constant(ConstantValue::Int(0)),
                                dst: dst.clone(),
                            },
                            Instruction::Jump(e_lbl.clone()),
                            Instruction::Label(t_lbl),
                            Instruction::Copy {
                                src: Value::Constant(ConstantValue::Int(1)),
                                dst: dst.clone(),
                            },
                            Instruction::Label(e_lbl),
                        ]);
                    }

                    dst
                }
                _ => {
                    // _C17_ 5.1.2.3
                    //
                    // If A is not sequenced before or after B, then A and B are
                    // unsequenced. Either operand may be evaluated first.
                    let dst = builder.new_var(ty.clone(), table);

                    let lhs = generate_ir_value(lhs, builder, table);
                    let rhs = generate_ir_value(rhs, builder, table);

                    builder.instructions.push(Instruction::Binary {
                        op: *op,
                        lhs,
                        rhs,
                        dst: dst.clone(),
                    });

                    dst
                }
            }
        }
        ast::Expression::Assignment { lvalue, rvalue, .. } => {
            let ast::Expression::Var {
                ident: (ident, _), ..
            } = &**lvalue
            else {
                panic!("lvalue of an expression should be a variable");
            };

            let dst = Value::Var {
                ident: Cow::Borrowed(ident),
            };

            let val = generate_ir_value(rvalue, builder, table);

            builder.instructions.push(Instruction::Copy {
                src: val,
                dst: dst.clone(),
            });

            dst
        }
        ast::Expression::Conditional {
            ty,
            cond,
            second,
            third,
        } => {
            let dst = builder.new_var(ty.clone(), table);

            let e_lbl = builder.new_label("cond.end");
            let rhs_lbl = builder.new_label("cond.false");

            let cond = generate_ir_value(cond, builder, table);

            builder.instructions.push(Instruction::JumpIfZero {
                cond,
                target: rhs_lbl.clone(),
            });

            let second = generate_ir_value(second, builder, table);
            builder.instructions.push(Instruction::Copy {
                src: second,
                dst: dst.clone(),
            });

            builder.instructions.extend([
                Instruction::Jump(e_lbl.clone()),
                Instruction::Label(rhs_lbl),
            ]);

            let third = generate_ir_value(third, builder, table);
            builder.instructions.push(Instruction::Copy {
                src: third,
                dst: dst.clone(),
            });

            builder.instructions.push(Instruction::Label(e_lbl));

            dst
        }
        ast::Expression::FnCall {
            ty,
            ident: (ident, _),
            args,
        } => {
            let dst = builder.new_var(ty.clone(), table);
            let mut ir_args = Vec::with_capacity(args.len());

            ir_args.extend(
                args.iter()
                    .map(|expr| generate_ir_value(expr, builder, table)),
            );

            builder.instructions.push(Instruction::FnCall {
                ident: ident.as_str(),
                args: ir_args,
                dst: dst.clone(),
            });

            dst
        }
    }
}
