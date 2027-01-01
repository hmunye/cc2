//! Abstract Syntax Tree
//!
//! Compiler pass that parses a stream of tokens into an abstract syntax tree
//! (_AST_).

use std::fmt;

use crate::compiler::frontend::lexer::{OperatorKind, Reserved, Token, TokenType};

use crate::compiler::frontend::parser::{SymbolTable, semantics};
use crate::compiler::frontend::types::{ConstantValue, Type};
use crate::{Context, Result, fmt_err, fmt_token_err};

/// Abstract Syntax Tree (_AST_).
#[derive(Debug)]
pub struct AST<'a> {
    pub program: Vec<Declaration<'a>>,
}

impl fmt::Display for AST<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Program")?;

        for decl in &self.program {
            decl.fmt_with_indent(f, 2)?;
        }

        Ok(())
    }
}

/// Declaration specifier.
#[derive(Debug, PartialEq, Eq)]
pub struct DeclarationSpec {
    pub ty: Type,
    pub storage: Option<StorageClass>,
}

impl fmt::Display for DeclarationSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(storage) = self.storage {
            write!(f, "{:?} {}", storage, self.ty)
        } else {
            write!(f, "{}", self.ty)
        }
    }
}

/// Storage-class specifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StorageClass {
    Static,
    Extern,
}

/// _AST_ declaration.
#[derive(Debug)]
pub enum Declaration<'a> {
    Var {
        specs: DeclarationSpec,
        ident: (String, Token<'a>),
        init: Option<Expression<'a>>,
    },
    Fn(Function<'a>),
}

impl Declaration<'_> {
    fn fmt_with_indent(&self, f: &mut fmt::Formatter<'_>, indent: usize) -> fmt::Result {
        let pad = "  ".repeat(indent);

        match self {
            var @ Declaration::Var { .. } => writeln!(f, "{pad}{var}"),
            Declaration::Fn(func) => func.fmt_with_indent(f, indent),
        }
    }
}

impl fmt::Display for Declaration<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Declaration::Var {
                specs,
                ident: (ident, _),
                init,
            } => match init {
                Some(expr) => write!(f, "{specs} {ident:?} = {expr}"),
                None => write!(
                    f,
                    "{specs} {ident:?}{}",
                    if specs.storage == Some(StorageClass::Extern) {
                        ""
                    } else {
                        " = <uninit>"
                    }
                ),
            },
            Declaration::Fn(func) => func.fmt_with_indent(f, 0),
        }
    }
}

/// _AST_ function parameter.
#[derive(Debug)]
pub struct Param<'a> {
    pub ty: Type,
    pub ident: (String, Token<'a>),
}

/// _AST_ function.
#[derive(Debug)]
pub struct Function<'a> {
    pub specs: DeclarationSpec,
    pub ident: (String, Token<'a>),
    pub params: Vec<Param<'a>>,
    pub body: Option<Block<'a>>,
}

impl Function<'_> {
    fn fmt_with_indent(&self, f: &mut fmt::Formatter<'_>, indent: usize) -> fmt::Result {
        let pad = "  ".repeat(indent);
        let params = self
            .params
            .iter()
            .map(|param| param.ident.0.as_str())
            .collect::<Vec<_>>()
            .join(", ");

        writeln!(f, "{pad}{} {:?}({params})", self.specs, self.ident.0)?;

        if let Some(body) = &self.body {
            body.fmt_with_indent(f, indent + 2)?;
        }

        Ok(())
    }
}

/// _AST_ block item.
#[derive(Debug)]
pub enum BlockItem<'a> {
    Stmt(Statement<'a>),
    Decl(Declaration<'a>),
}

impl BlockItem<'_> {
    fn fmt_with_indent(&self, f: &mut fmt::Formatter<'_>, indent: usize) -> fmt::Result {
        let pad = "  ".repeat(indent);

        match self {
            BlockItem::Stmt(stmt) => stmt.fmt_with_indent(f, indent),
            BlockItem::Decl(decl) => {
                writeln!(f, "{pad}{decl}")
            }
        }
    }
}

/// _AST_ block.
#[derive(Debug)]
pub struct Block<'a> {
    pub items: Vec<BlockItem<'a>>,
}

impl Block<'_> {
    fn fmt_with_indent(&self, f: &mut fmt::Formatter<'_>, indent: usize) -> fmt::Result {
        let pad = "  ".repeat(indent);

        writeln!(f, "{pad}Block: {{")?;

        for item in &self.items {
            item.fmt_with_indent(f, indent + 2)?;
        }

        writeln!(f, "{pad}}}")
    }
}

/// _AST_ `for` statement initial clause.
#[derive(Debug)]
pub enum ForInit<'a> {
    Decl(Declaration<'a>),
    Expr(Option<Expression<'a>>),
}

/// _AST_ labeled statement.
#[derive(Debug)]
pub enum LabeledStatement<'a> {
    Label {
        label: String,
        stmt: Box<Statement<'a>>,
        /// `label` identifier token.
        token: Token<'a>,
    },
    Case {
        label: String,
        expr: Expression<'a>,
        stmt: Box<Statement<'a>>,
        /// `case` keyword token.
        token: Token<'a>,
    },
    Default {
        label: String,
        stmt: Box<Statement<'a>>,
        /// `default` keyword token.
        token: Token<'a>,
    },
}

/// _AST_ `case` label and expression.
#[derive(Debug)]
pub struct SwitchCase<'a> {
    pub label: String,
    pub expr: Expression<'a>,
}

/// _AST_ statement.
#[derive(Debug)]
pub enum Statement<'a> {
    Return(Expression<'a>),
    Expression(Expression<'a>),
    If {
        cond: Expression<'a>,
        then: Box<Statement<'a>>,
        opt_else: Option<Box<Statement<'a>>>,
    },
    Compound(Block<'a>),
    Label(LabeledStatement<'a>),
    Goto {
        target: String,
        /// `goto` keyword token.
        token: Token<'a>,
    },
    Break {
        label: String,
        /// `break` keyword token.
        token: Token<'a>,
    },
    Continue {
        label: String,
        /// `continue` keyword token.
        token: Token<'a>,
    },
    While {
        cond: Expression<'a>,
        stmt: Box<Statement<'a>>,
        label: String,
    },
    Do {
        stmt: Box<Statement<'a>>,
        cond: Expression<'a>,
        label: String,
    },
    For {
        init: Box<ForInit<'a>>,
        cond: Option<Expression<'a>>,
        post: Option<Expression<'a>>,
        stmt: Box<Statement<'a>>,
        label: String,
    },
    Switch {
        cond: Expression<'a>,
        stmt: Box<Statement<'a>>,
        cases: Vec<SwitchCase<'a>>,
        default_label: Option<String>,
        switch_label: String,
        /// `switch` keyword token.
        token: Token<'a>,
    },
    Empty,
}

impl Statement<'_> {
    fn fmt_with_indent(&self, f: &mut fmt::Formatter<'_>, indent: usize) -> fmt::Result {
        let pad = "  ".repeat(indent);

        match self {
            Statement::Return(expr) => {
                writeln!(f, "{pad}Return {expr}")
            }
            Statement::Expression(expr) => {
                writeln!(f, "{pad}{expr}")
            }
            Statement::If {
                cond,
                then,
                opt_else,
            } => {
                writeln!(f, "{pad}If ({cond})")?;
                writeln!(f, "{pad}Then:")?;
                then.fmt_with_indent(f, indent + 2)?;

                if let Some(stmt) = opt_else {
                    writeln!(f, "{pad}Else:")?;
                    stmt.fmt_with_indent(f, indent + 2)?;
                }

                Ok(())
            }
            Statement::Compound(block) => block.fmt_with_indent(f, indent),
            Statement::Label(label_stmt) => match label_stmt {
                LabeledStatement::Label { label, stmt, .. } => {
                    writeln!(f, "{pad}Label {label:?}:")?;
                    stmt.fmt_with_indent(f, indent + 2)
                }
                LabeledStatement::Case {
                    label, expr, stmt, ..
                } => {
                    writeln!(f, "{pad}Case <label {label:?}> {expr}:")?;
                    stmt.fmt_with_indent(f, indent + 2)
                }
                LabeledStatement::Default { label, stmt, .. } => {
                    writeln!(f, "{pad}Default <label {label:?}>:")?;
                    stmt.fmt_with_indent(f, indent + 2)
                }
            },
            Statement::Goto { target, .. } => {
                writeln!(f, "{pad}Goto {target:?}")
            }
            Statement::Break { label, .. } => {
                writeln!(f, "{pad}Break <label {label:?}>")
            }
            Statement::Continue { label, .. } => {
                writeln!(f, "{pad}Continue <label {label:?}>")
            }
            Statement::While { cond, stmt, label } => {
                writeln!(f, "{pad}While <label {label:?}> ({cond})")?;
                stmt.fmt_with_indent(f, indent + 2)
            }
            Statement::Do { stmt, cond, label } => {
                writeln!(f, "{pad}Do <label {label:?}>")?;
                stmt.fmt_with_indent(f, indent + 2)?;
                writeln!(f, "{}/* while */ ({cond})", "  ".repeat(indent + 2))
            }
            Statement::For {
                init,
                cond,
                post,
                stmt,
                label,
            } => {
                let init_fmt = match &**init {
                    ForInit::Decl(decl) => format!("Decl: {decl}"),
                    ForInit::Expr(expr) => {
                        expr.as_ref().map_or_else(String::new, ToString::to_string)
                    }
                };

                let cond_fmt = cond.as_ref().map_or_else(String::new, ToString::to_string);
                let post_fmt = post.as_ref().map_or_else(String::new, ToString::to_string);

                writeln!(
                    f,
                    "{pad}For <label {label:?}> ({init_fmt}; {cond_fmt}; {post_fmt})",
                )?;

                stmt.fmt_with_indent(f, indent + 2)
            }
            Statement::Switch {
                cond,
                stmt,
                switch_label,
                ..
            } => {
                writeln!(f, "{pad}Switch <label {switch_label:?}> ({cond})")?;
                stmt.fmt_with_indent(f, indent + 2)
            }
            Statement::Empty => {
                writeln!(f, "{pad}Empty \";\"")
            }
        }
    }
}

/// _AST_ expression.
#[derive(Debug, Clone)]
pub enum Expression<'a> {
    Constant(ConstantValue),
    Var {
        ty: Type,
        ident: (String, Token<'a>),
    },
    Cast {
        ty: Type,
        expr: Box<Expression<'a>>,
    },
    Unary {
        ty: Type,
        op: UnaryOperator,
        expr: Box<Expression<'a>>,
        is_prefix: bool,
        token: Token<'a>,
    },
    Binary {
        ty: Type,
        op: BinaryOperator,
        lhs: Box<Expression<'a>>,
        rhs: Box<Expression<'a>>,
        token: Token<'a>,
    },
    Assignment {
        ty: Type,
        lvalue: Box<Expression<'a>>,
        rvalue: Box<Expression<'a>>,
        token: Token<'a>,
    },
    Conditional {
        ty: Type,
        cond: Box<Expression<'a>>,
        second: Box<Expression<'a>>,
        third: Box<Expression<'a>>,
    },
    FnCall {
        ty: Type,
        ident: (String, Token<'a>),
        args: Vec<Expression<'a>>,
    },
}

impl<'a> Expression<'a> {
    /// Returns the `Type` of the expression.
    pub fn ty(&self) -> Type {
        match self {
            Expression::Constant(v) => v.ty(),
            Expression::Var { ty, .. }
            | Expression::Cast { ty, .. }
            | Expression::Unary { ty, .. }
            | Expression::Binary { ty, .. }
            | Expression::Assignment { ty, .. }
            | Expression::Conditional { ty, .. }
            | Expression::FnCall { ty, .. } => ty.clone(),
        }
    }

    /// Converts the expression to the specified [`Type`].
    pub fn cast_to(self, ty: Type) -> Expression<'a> {
        if self.ty() == ty {
            return self;
        }

        Expression::Cast {
            ty,
            expr: Box::new(self),
        }
    }
}

impl fmt::Display for Expression<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Expression::Constant(v) => write!(f, "{}({v})", v.ty()),
            Expression::Var {
                ty,
                ident: (ident, _),
            } => write!(f, "Var({ty} {ident:?})"),
            Expression::Cast { ty, expr } => write!(f, "({ty}){expr}"),
            Expression::Unary {
                op,
                expr,
                is_prefix,
                ..
            } => {
                if *is_prefix {
                    write!(f, "{op}{expr}")
                } else {
                    write!(f, "{expr}{op}")
                }
            }
            Expression::Binary { op, lhs, rhs, .. } => {
                write!(f, "{lhs} {op} {rhs}")
            }
            Expression::Assignment {
                ty, lvalue, rvalue, ..
            } => {
                write!(f, "{ty} {lvalue} = {rvalue}")
            }
            Expression::Conditional {
                cond,
                second,
                third,
                ..
            } => {
                write!(f, "{cond} ? {second} : {third}")
            }
            Expression::FnCall {
                ty,
                ident: (ident, _),
                args,
            } => {
                let args_str = args
                    .iter()
                    .map(|a| format!("{a}"))
                    .collect::<Vec<_>>()
                    .join(", ");

                write!(f, "{ty} {ident:?} ({args_str})")
            }
        }
    }
}

/// _AST_ unary operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOperator {
    Complement,
    Negate,
    Not,
    Increment,
    Decrement,
}

impl fmt::Display for UnaryOperator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let op = match self {
            UnaryOperator::Complement => "~",
            UnaryOperator::Negate => "-",
            UnaryOperator::Not => "!",
            UnaryOperator::Increment => "++",
            UnaryOperator::Decrement => "--",
        };

        write!(f, "{op}")
    }
}

/// _AST_ binary operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOperator {
    Add,
    Subtract,
    Multiply,
    Divide,
    Modulo,
    BitAnd,
    BitOr,
    BitXor,
    ShiftLeft,
    ShiftRight,
    LogAnd,
    LogOr,
    Eq,
    NotEq,
    OrdLess,
    OrdLessEq,
    OrdGreater,
    OrdGreaterEq,
    Assign,
    AssignAdd,
    AssignSubtract,
    AssignMultiply,
    AssignDivide,
    AssignModulo,
    AssignBitAnd,
    AssignBitOr,
    AssignBitXor,
    AssignShiftLeft,
    AssignShiftRight,
    // NOTE: Parsed as a binary operator but not evaluated as one.
    Conditional,
}

impl BinaryOperator {
    /// Returns the operator's precedence, with higher values indicating
    /// tighter binding.
    pub const fn precedence(self) -> u8 {
        match self {
            // _C17_ 6.5.16 (assignment-expression)
            BinaryOperator::Assign
            | BinaryOperator::AssignAdd
            | BinaryOperator::AssignSubtract
            | BinaryOperator::AssignMultiply
            | BinaryOperator::AssignDivide
            | BinaryOperator::AssignModulo
            | BinaryOperator::AssignBitAnd
            | BinaryOperator::AssignBitOr
            | BinaryOperator::AssignBitXor
            | BinaryOperator::AssignShiftLeft
            | BinaryOperator::AssignShiftRight => 3,
            // _C17_ 6.5.15 (conditional-expression)
            BinaryOperator::Conditional => 4,
            // _C17_ 6.5.14 (logical-OR-expression)
            BinaryOperator::LogOr => 5,
            // _C17_ 6.5.13 (logical-AND-expression)
            BinaryOperator::LogAnd => 6,
            // _C17_ 6.5.12 (inclusive-OR-expression)
            BinaryOperator::BitOr => 7,
            // _C17_ 6.5.11 (exclusive-OR-expression)
            BinaryOperator::BitXor => 8,
            // _C17_ 6.5.10 (AND-expression)
            BinaryOperator::BitAnd => 9,
            // _C17_ 6.5.9 (equality-expression)
            BinaryOperator::Eq | BinaryOperator::NotEq => 10,
            // _C17_ 6.5.8 (relational-expression)
            BinaryOperator::OrdLess
            | BinaryOperator::OrdLessEq
            | BinaryOperator::OrdGreater
            | BinaryOperator::OrdGreaterEq => 11,
            // _C17_ 6.5.7 (shift-expression)
            BinaryOperator::ShiftLeft | BinaryOperator::ShiftRight => 12,
            // _C17_ 6.5.6 (additive-expression)
            BinaryOperator::Add | BinaryOperator::Subtract => 13,
            // _C17_ 6.5.5 (multiplicative-expression)
            BinaryOperator::Multiply | BinaryOperator::Divide | BinaryOperator::Modulo => 14,
        }
    }
}

impl fmt::Display for BinaryOperator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let op = match self {
            BinaryOperator::Add => "+",
            BinaryOperator::Subtract => "-",
            BinaryOperator::Multiply => "*",
            BinaryOperator::Divide => "/",
            BinaryOperator::Modulo => "%",
            BinaryOperator::BitAnd => "&",
            BinaryOperator::BitOr => "|",
            BinaryOperator::BitXor => "^",
            BinaryOperator::ShiftLeft => "<<",
            BinaryOperator::ShiftRight => ">>",
            BinaryOperator::LogAnd => "&&",
            BinaryOperator::LogOr => "||",
            BinaryOperator::Eq => "==",
            BinaryOperator::NotEq => "!=",
            BinaryOperator::OrdLess => "<",
            BinaryOperator::OrdLessEq => "<=",
            BinaryOperator::OrdGreater => ">",
            BinaryOperator::OrdGreaterEq => ">=",
            BinaryOperator::Assign => "=",
            BinaryOperator::AssignAdd => "+=",
            BinaryOperator::AssignSubtract => "-=",
            BinaryOperator::AssignMultiply => "*=",
            BinaryOperator::AssignDivide => "/=",
            BinaryOperator::AssignModulo => "%=",
            BinaryOperator::AssignBitAnd => "&=",
            BinaryOperator::AssignBitOr => "|=",
            BinaryOperator::AssignBitXor => "^=",
            BinaryOperator::AssignShiftLeft => "<<=",
            BinaryOperator::AssignShiftRight => ">>=",
            BinaryOperator::Conditional => "?",
        };

        write!(f, "{op}")
    }
}

/// Parses an abstract syntax tree (_AST_) from a `Token` iterator.
///
/// # Errors
///
/// Returns an error if a token is invalid or the token sequence does not form
/// a valid _AST_.
pub fn parse_ast<'a, I: Iterator<Item = Result<Token<'a>>>>(
    ctx: &Context<'_>,
    iter: std::iter::Peekable<I>,
) -> Result<(AST<'a>, SymbolTable)> {
    let ast = parse_program(ctx, iter)?;

    let (ast, table) = semantics::symbol_resolution(ast, ctx)?;

    let ast = semantics::type_resolution(ast, ctx, &table)?;
    let ast = semantics::label_resolution(ast, ctx)?;
    let ast = semantics::ctrl_resolution(ast, ctx)?;
    let ast = semantics::switch_resolution(ast, ctx)?;

    Ok((ast, table))
}

/// Parses an _AST_ program from a `Token` iterator.
///
/// # Errors
///
/// Returns an error if a token is invalid or the token sequence does not form
/// a valid _AST_ program.
fn parse_program<'a, I: Iterator<Item = Result<Token<'a>>>>(
    ctx: &Context<'_>,
    mut iter: std::iter::Peekable<I>,
) -> Result<AST<'a>> {
    let mut program = vec![];

    while iter.peek().is_some() {
        program.push(parse_declaration(ctx, &mut iter)?);
    }

    Ok(AST { program })
}

/// Parses an _AST_ declaration from a `Token` iterator.
///
/// # Errors
///
/// Returns an error if a token is invalid or the token sequence does not form
/// a valid _AST_ declaration.
fn parse_declaration<'a, I: Iterator<Item = Result<Token<'a>>>>(
    ctx: &Context<'_>,
    iter: &mut std::iter::Peekable<I>,
) -> Result<Declaration<'a>> {
    let specs = parse_declaration_specs(ctx, iter)?;
    let (ident, token) = parse_ident(ctx, iter)?;

    let mut init = None;

    if let Some(tok) = iter.peek().map(Result::as_ref).transpose()? {
        match &tok.ty {
            TokenType::Operator(OperatorKind::Assign) => {
                // Consume the "=" token.
                let _ = iter.next();
                init = Some(parse_expression(ctx, iter, 0)?);
            }
            TokenType::LParen => {
                return Ok(Declaration::Fn(parse_function(
                    ctx,
                    iter,
                    Some((specs, ident, token)),
                )?));
            }
            _ => {}
        }
    }

    expect_token(ctx, iter, TokenType::Semicolon)?;

    Ok(Declaration::Var {
        specs,
        ident: (ident, token),
        init,
    })
}

/// Parses an _AST_ function from a `Token` iterator, optionally accepting a
/// partial function signature.
///
/// # Errors
///
/// Returns an error if a token is invalid or the token sequence does not form
/// a valid _AST_ function.
fn parse_function<'a, I: Iterator<Item = Result<Token<'a>>>>(
    ctx: &Context<'_>,
    iter: &mut std::iter::Peekable<I>,
    sig: Option<(DeclarationSpec, String, Token<'a>)>,
) -> Result<Function<'a>> {
    let (specs, ident, token) = if let Some(sig) = sig {
        sig
    } else {
        let specs = parse_declaration_specs(ctx, iter)?;
        let (ident, token) = parse_ident(ctx, iter)?;

        (specs, ident, token)
    };

    expect_token(ctx, iter, TokenType::LParen)?;
    let params = parse_params(ctx, iter)?;
    expect_token(ctx, iter, TokenType::RParen)?;

    let specs = DeclarationSpec {
        ty: Type::Fn {
            params: params.iter().map(|p| p.ty.clone()).collect(),
            ret: Box::new(specs.ty),
        },
        storage: specs.storage,
    };

    if let Some(tok) = iter.peek().map(Result::as_ref).transpose()?
        && matches!(tok.ty, TokenType::Semicolon)
    {
        // Consume the ";" token.
        let _ = iter.next();

        return Ok(Function {
            specs,
            ident: (ident, token),
            params,
            body: None,
        });
    }

    let body = parse_block(ctx, iter)?;

    Ok(Function {
        specs,
        ident: (ident, token),
        params,
        body: Some(body),
    })
}

/// Parses an _AST_ parameter list from a `Token` iterator.
///
/// # Errors
///
/// Returns an error if a token is invalid or the token sequence does not form
/// a valid _AST_ parameter list.
fn parse_params<'a, I: Iterator<Item = Result<Token<'a>>>>(
    ctx: &Context<'_>,
    iter: &mut std::iter::Peekable<I>,
) -> Result<Vec<Param<'a>>> {
    let mut params = vec![];

    if let Some(token) = iter.peek().map(Result::as_ref).transpose()? {
        if is_type(&token.ty) {
            let ty = parse_type(ctx, iter)?;
            let (ident, token) = parse_ident(ctx, iter)?;

            params.push(Param {
                ty,
                ident: (ident, token),
            });

            while let Some(token) = iter.peek().map(Result::as_ref).transpose()?
                && matches!(token.ty, TokenType::Comma)
            {
                // Consume the "," token.
                let _ = iter.next();

                let ty = parse_type(ctx, iter)?;
                let (ident, token) = parse_ident(ctx, iter)?;

                params.push(Param {
                    ty,
                    ident: (ident, token),
                });
            }

            Ok(params)
        } else {
            match token.ty {
                TokenType::Keyword(Reserved::Void) => {
                    // Consume the "void" token.
                    let _ = iter.next();
                    Ok(params)
                }
                TokenType::RParen => {
                    // NOTE: Not consuming the ")" token.
                    Ok(params)
                }
                TokenType::Keyword(Reserved::Static | Reserved::Extern) => {
                    let tok_str = format!("{token:?}");
                    let line_content = ctx.from_src(token.location.line_span);

                    Err(fmt_token_err!(
                        token.location.file_path.display(),
                        token.location.line,
                        token.location.col,
                        tok_str,
                        tok_str.len() - 1,
                        line_content,
                        "storage class specified for parameter"
                    ))
                }
                _ => {
                    let tok_str = format!("{token:?}");
                    let line_content = ctx.from_src(token.location.line_span);

                    Err(fmt_token_err!(
                        token.location.file_path.display(),
                        token.location.line,
                        token.location.col,
                        tok_str,
                        tok_str.len() - 1,
                        line_content,
                        "unknown type name '{tok_str}'"
                    ))
                }
            }
        }
    } else {
        Err(fmt_err!(ctx.program, "expected '<params>' at end of input"))
    }
}

/// Parses _AST_ declaration specifiers from a `Token` iterator.
///
/// # Errors
///
/// Returns an error if a token is invalid or the token sequence does not form
/// valid _AST_ declaration specifiers.
fn parse_declaration_specs<'a, I: Iterator<Item = Result<Token<'a>>>>(
    ctx: &Context<'_>,
    iter: &mut std::iter::Peekable<I>,
) -> Result<DeclarationSpec> {
    let mut types = vec![];
    let mut storage = None;

    while let Some(token) = iter.peek().map(Result::as_ref).transpose()? {
        if is_type(&token.ty) {
            types.push(*token);

            // Consume the "type" specifier.
            let _ = iter.next();
        } else {
            match token.ty {
                TokenType::Keyword(Reserved::Static | Reserved::Extern) => {
                    if storage.is_some() {
                        let tok_str = format!("{token:?}");
                        let line_content = ctx.from_src(token.location.line_span);

                        return Err(fmt_token_err!(
                            token.location.file_path.display(),
                            token.location.line,
                            token.location.col,
                            tok_str,
                            tok_str.len() - 1,
                            line_content,
                            "multiple storage classes in declaration specifiers"
                        ));
                    }

                    if token.ty == TokenType::Keyword(Reserved::Static) {
                        storage = Some(StorageClass::Static);
                    } else {
                        storage = Some(StorageClass::Extern);
                    }

                    // Consume the "storage-class" token.
                    let _ = iter.next();
                }
                _ => break,
            }
        }
    }

    if types.is_empty() {
        if let Some(token) = iter.peek().map(Result::as_ref).transpose()? {
            let tok_str = format!("{token:?}");
            let line_content = ctx.from_src(token.location.line_span);

            return Err(fmt_token_err!(
                token.location.file_path.display(),
                token.location.line,
                token.location.col,
                tok_str,
                tok_str.len() - 1,
                line_content,
                "type specifier missing in declaration"
            ));
        } else {
            return Err(fmt_err!(
                ctx.program,
                "expected '<decl_specs>' at end of input"
            ));
        }
    }

    let mut pos = 0;
    let mut ty = None;

    while pos < types.len() {
        let remaining = &types[pos..];
        let mut tok_iter = remaining.iter().copied().map(Ok).peekable();

        ty = Some(parse_type(ctx, &mut tok_iter)?);

        let consumed = remaining.len() - tok_iter.count();
        debug_assert!(
            consumed > 0,
            "parse_type must consume at least one type specifier"
        );

        pos += consumed;

        if pos < types.len() {
            let token = types[pos];
            let tok_str = format!("{token:?}");
            let line_content = ctx.from_src(token.location.line_span);

            return Err(fmt_token_err!(
                token.location.file_path.display(),
                token.location.line,
                token.location.col,
                tok_str,
                tok_str.len() - 1,
                line_content,
                "two or more data types in declaration specifiers"
            ));
        }
    }

    Ok(DeclarationSpec {
        ty: ty.expect("type specifier should have been parsed"),
        storage,
    })
}

/// Parses an _AST_ block from a `Token` iterator.
///
/// # Errors
///
/// Returns an error if a token is invalid or the token sequence does not form
/// a valid _AST_ block.
fn parse_block<'a, I: Iterator<Item = Result<Token<'a>>>>(
    ctx: &Context<'_>,
    iter: &mut std::iter::Peekable<I>,
) -> Result<Block<'a>> {
    expect_token(ctx, iter, TokenType::LBrace)?;

    let mut items = vec![];

    while let Some(token) = iter.peek().map(Result::as_ref).transpose()? {
        if token.ty == TokenType::RBrace {
            break;
        }

        items.push(parse_block_item(ctx, iter)?);
    }

    expect_token(ctx, iter, TokenType::RBrace)?;

    Ok(Block { items })
}

/// Parses an _AST_ block item from a `Token` iterator.
///
/// # Errors
///
/// Returns an error if a token is invalid or the token sequence does not form
/// a valid _AST_ block item.
fn parse_block_item<'a, I: Iterator<Item = Result<Token<'a>>>>(
    ctx: &Context<'_>,
    iter: &mut std::iter::Peekable<I>,
) -> Result<BlockItem<'a>> {
    if let Some(token) = iter.peek().map(Result::as_ref).transpose()? {
        if is_specifier(&token.ty) {
            Ok(BlockItem::Decl(parse_declaration(ctx, iter)?))
        } else {
            Ok(BlockItem::Stmt(parse_statement(ctx, iter)?))
        }
    } else {
        Err(fmt_err!(
            ctx.program,
            "expected '<block_item>' at end of input"
        ))
    }
}

/// Parses an _AST_ `for` statement initial clause from a `Token` iterator.
///
/// # Errors
///
/// Returns an error if a token is invalid or the token sequence does not form
/// a valid _AST_ `for` statement initial clause.
fn parse_for_init<'a, I: Iterator<Item = Result<Token<'a>>>>(
    ctx: &Context<'_>,
    iter: &mut std::iter::Peekable<I>,
) -> Result<ForInit<'a>> {
    if let Some(token) = iter.peek().map(Result::as_ref).transpose()? {
        if is_specifier(&token.ty) {
            match parse_declaration(ctx, iter)? {
                var @ Declaration::Var { .. } => Ok(ForInit::Decl(var)),
                Declaration::Fn(f) => {
                    let token = &f.ident.1;

                    let tok_str = format!("{token:?}");
                    let line_content = ctx.from_src(token.location.line_span);

                    Err(fmt_token_err!(
                        token.location.file_path.display(),
                        token.location.line,
                        token.location.col,
                        tok_str,
                        tok_str.len() - 1,
                        line_content,
                        "declaration of non-variable '{tok_str}' in 'for' loop initial declaration"
                    ))
                }
            }
        } else {
            let expr = parse_opt_expression(ctx, iter, TokenType::Semicolon)?;

            expect_token(ctx, iter, TokenType::Semicolon)?;

            Ok(ForInit::Expr(expr))
        }
    } else {
        Err(fmt_err!(
            ctx.program,
            "expected '<for_init>' at end of input"
        ))
    }
}

/// Parses an _AST_ statement from a `Token` iterator.
///
/// # Errors
///
/// Returns an error if a token is invalid or the token sequence does not form
/// a valid _AST_ statement.
fn parse_statement<'a, I: Iterator<Item = Result<Token<'a>>>>(
    ctx: &Context<'_>,
    iter: &mut std::iter::Peekable<I>,
) -> Result<Statement<'a>> {
    if let Some(token) = iter.peek().map(Result::as_ref).transpose()? {
        match token.ty {
            TokenType::Keyword(Reserved::Return) => {
                // Consume the "return" token.
                let _ = iter.next();

                let expr = parse_expression(ctx, iter, 0)?;
                expect_token(ctx, iter, TokenType::Semicolon)?;

                Ok(Statement::Return(expr))
            }
            TokenType::Keyword(Reserved::If) => {
                // Consume the "if" token.
                let _ = iter.next();

                expect_token(ctx, iter, TokenType::LParen)?;
                let expr = parse_expression(ctx, iter, 0)?;
                expect_token(ctx, iter, TokenType::RParen)?;

                let stmt = parse_statement(ctx, iter)?;

                let opt_else = if let Some(token) = iter.peek().map(Result::as_ref).transpose()?
                    && let TokenType::Keyword(kw) = token.ty
                    && matches!(kw, Reserved::Else)
                {
                    // Consume the "else" token.
                    let _ = iter.next();
                    Some(Box::new(parse_statement(ctx, iter)?))
                } else {
                    None
                };

                Ok(Statement::If {
                    cond: expr,
                    then: Box::new(stmt),
                    opt_else,
                })
            }
            TokenType::LBrace => Ok(Statement::Compound(parse_block(ctx, iter)?)),
            TokenType::Keyword(Reserved::Goto) => {
                // Consume the "goto" token.
                let token = iter
                    .next()
                    .expect("next token should be present")
                    .expect("next token should be ok");

                let (target, _) = parse_ident(ctx, iter)?;

                expect_token(ctx, iter, TokenType::Semicolon)?;

                Ok(Statement::Goto { target, token })
            }
            TokenType::Keyword(Reserved::Break) => {
                // Consume the "break" token.
                let token = iter
                    .next()
                    .expect("next token should be present")
                    .expect("next token should be ok");

                expect_token(ctx, iter, TokenType::Semicolon)?;

                Ok(Statement::Break {
                    // Label assigned during the control-flow labeling pass.
                    label: String::new(),
                    token,
                })
            }
            TokenType::Keyword(Reserved::Continue) => {
                // Consume the "continue" token.
                let token = iter
                    .next()
                    .expect("next token should be present")
                    .expect("next token should be ok");

                expect_token(ctx, iter, TokenType::Semicolon)?;

                Ok(Statement::Continue {
                    // Label assigned during the control-flow labeling pass.
                    label: String::new(),
                    token,
                })
            }
            TokenType::Keyword(Reserved::While) => {
                // Consume the "while" token.
                let _ = iter.next();

                expect_token(ctx, iter, TokenType::LParen)?;

                let cond = parse_expression(ctx, iter, 0)?;

                expect_token(ctx, iter, TokenType::RParen)?;

                let stmt = parse_statement(ctx, iter)?;

                Ok(Statement::While {
                    cond,
                    stmt: Box::new(stmt),
                    // Label assigned during the control-flow labeling pass.
                    label: String::new(),
                })
            }
            TokenType::Keyword(Reserved::Do) => {
                // Consume the "do" token.
                let _ = iter.next();

                let stmt = parse_statement(ctx, iter)?;

                expect_token(ctx, iter, TokenType::Keyword(Reserved::While))?;

                expect_token(ctx, iter, TokenType::LParen)?;

                let cond = parse_expression(ctx, iter, 0)?;

                expect_token(ctx, iter, TokenType::RParen)?;
                expect_token(ctx, iter, TokenType::Semicolon)?;

                Ok(Statement::Do {
                    stmt: Box::new(stmt),
                    cond,
                    // Label assigned during the control-flow labeling pass.
                    label: String::new(),
                })
            }
            TokenType::Keyword(Reserved::For) => {
                // Consume the "for" token.
                let _ = iter.next();

                expect_token(ctx, iter, TokenType::LParen)?;

                let opt_init = parse_for_init(ctx, iter)?;

                let cond = parse_opt_expression(ctx, iter, TokenType::Semicolon)?;
                expect_token(ctx, iter, TokenType::Semicolon)?;

                let post = parse_opt_expression(ctx, iter, TokenType::RParen)?;
                expect_token(ctx, iter, TokenType::RParen)?;

                let stmt = parse_statement(ctx, iter)?;

                Ok(Statement::For {
                    init: Box::new(opt_init),
                    cond,
                    post,
                    stmt: Box::new(stmt),
                    // Label assigned during the control-flow labeling pass.
                    label: String::new(),
                })
            }
            TokenType::Keyword(Reserved::Switch) => {
                // Consume the "switch" token.
                let token = iter
                    .next()
                    .expect("next token should be present")
                    .expect("next token should be ok");

                expect_token(ctx, iter, TokenType::LParen)?;
                let expr = parse_expression(ctx, iter, 0)?;
                expect_token(ctx, iter, TokenType::RParen)?;

                let stmt = parse_statement(ctx, iter)?;

                Ok(Statement::Switch {
                    cond: expr,
                    stmt: Box::new(stmt),
                    cases: vec![],
                    default_label: None,
                    // Label assigned during the control-flow labeling pass.
                    switch_label: String::new(),
                    token,
                })
            }
            TokenType::Keyword(Reserved::Case) => {
                // Consume the "case" token.
                let token = iter
                    .next()
                    .expect("next token should be present")
                    .expect("next token should be ok");

                let expr = parse_expression(ctx, iter, 0)?;

                expect_token(ctx, iter, TokenType::Colon)?;

                let stmt = parse_statement(ctx, iter)?;

                Ok(Statement::Label(LabeledStatement::Case {
                    // Label assigned during the control-flow labeling pass.
                    label: String::new(),
                    expr,
                    stmt: Box::new(stmt),
                    token,
                }))
            }
            TokenType::Keyword(Reserved::Default) => {
                // Consume the "default" token.
                let token = iter
                    .next()
                    .expect("next token should be present")
                    .expect("next token should be ok");

                expect_token(ctx, iter, TokenType::Colon)?;

                let stmt = parse_statement(ctx, iter)?;

                Ok(Statement::Label(LabeledStatement::Default {
                    // Label assigned during the control-flow labeling pass.
                    label: String::new(),
                    stmt: Box::new(stmt),
                    token,
                }))
            }
            TokenType::Semicolon => {
                // Consume the ";" token.
                let _ = iter.next();

                Ok(Statement::Empty)
            }
            _ => {
                let expr = parse_expression(ctx, iter, 0)?;

                // Check if the expression is followed by a colon, indicating a
                // labeled statement.
                if let Some(token) = iter.peek().map(Result::as_ref).transpose()?
                    && token.ty == TokenType::Colon
                {
                    if let Expression::Var {
                        ident: (ident, token),
                        ..
                    } = expr
                    {
                        // Consume the ":" token.
                        let _ = iter.next();

                        let stmt = parse_statement(ctx, iter)?;

                        Ok(Statement::Label(LabeledStatement::Label {
                            label: ident,
                            stmt: Box::new(stmt),
                            token,
                        }))
                    } else {
                        let tok_str = format!("{token:?}");
                        let line_content = ctx.from_src(token.location.line_span);

                        Err(fmt_token_err!(
                            token.location.file_path.display(),
                            token.location.line,
                            token.location.col,
                            tok_str,
                            tok_str.len() - 1,
                            line_content,
                            "expected ';' before '{tok_str}' token"
                        ))
                    }
                } else {
                    expect_token(ctx, iter, TokenType::Semicolon)?;
                    Ok(Statement::Expression(expr))
                }
            }
        }
    } else {
        Err(fmt_err!(
            ctx.program,
            "expected '<statement>' at end of input"
        ))
    }
}

/// Parses an _AST_ expression from a `Token` iterator.
///
/// # Errors
///
/// Returns an error if a token is invalid or the token sequence does not form
/// a valid _AST_ expression.
fn parse_expression<'a, I: Iterator<Item = Result<Token<'a>>>>(
    ctx: &Context<'_>,
    iter: &mut std::iter::Peekable<I>,
    min_precedence: u8,
) -> Result<Expression<'a>> {
    let mut lhs = parse_factor(ctx, iter)?;
    let mut next = iter.peek().map(Result::as_ref).transpose()?;

    while let Some(token) = next {
        let Some(binop) = ty_to_binop(&token.ty) else {
            break;
        };

        if binop.precedence() < min_precedence {
            break;
        }

        // Consume the peeked token.
        let token = iter
            .next()
            .expect("next token should be present")
            .expect("next token should be ok");

        match binop {
            BinaryOperator::Assign => {
                // Parse `rhs` at the same precedence to support right
                // associative operators.
                let rhs = parse_expression(ctx, iter, binop.precedence())?;

                lhs = Expression::Assignment {
                    // NOTE: Placeholder type; actual type is assigned during
                    // type checking semantic pass.
                    ty: Type::Int,
                    lvalue: Box::new(lhs),
                    rvalue: Box::new(rhs),
                    token,
                };
            }
            BinaryOperator::AssignAdd
            | BinaryOperator::AssignSubtract
            | BinaryOperator::AssignMultiply
            | BinaryOperator::AssignDivide
            | BinaryOperator::AssignModulo
            | BinaryOperator::AssignBitAnd
            | BinaryOperator::AssignBitOr
            | BinaryOperator::AssignBitXor
            | BinaryOperator::AssignShiftLeft
            | BinaryOperator::AssignShiftRight => {
                let op = match binop {
                    BinaryOperator::AssignAdd => BinaryOperator::Add,
                    BinaryOperator::AssignSubtract => BinaryOperator::Subtract,
                    BinaryOperator::AssignMultiply => BinaryOperator::Multiply,
                    BinaryOperator::AssignDivide => BinaryOperator::Divide,
                    BinaryOperator::AssignModulo => BinaryOperator::Modulo,
                    BinaryOperator::AssignBitAnd => BinaryOperator::BitAnd,
                    BinaryOperator::AssignBitOr => BinaryOperator::BitOr,
                    BinaryOperator::AssignBitXor => BinaryOperator::BitXor,
                    BinaryOperator::AssignShiftLeft => BinaryOperator::ShiftLeft,
                    BinaryOperator::AssignShiftRight => BinaryOperator::ShiftRight,
                    _ => unreachable!(
                        "non-assignment expression operators should not reach this match arm"
                    ),
                };

                // Parse `rhs` at the same precedence to support right
                // associative operators.
                let rhs = parse_expression(ctx, iter, binop.precedence())?;

                let rhs = Expression::Binary {
                    // NOTE: Placeholder type; actual type is assigned during
                    // type checking semantic pass.
                    ty: Type::Int,
                    op,
                    lhs: Box::new(lhs.clone()),
                    rhs: Box::new(rhs),
                    token,
                };

                lhs = Expression::Assignment {
                    // NOTE: Placeholder type; actual type is assigned during
                    // type checking semantic pass.
                    ty: Type::Int,
                    lvalue: Box::new(lhs),
                    rvalue: Box::new(rhs),
                    token,
                };
            }
            BinaryOperator::Conditional => {
                let second = parse_expression(ctx, iter, 0)?;

                expect_token(ctx, iter, TokenType::Colon)?;

                // Parse `rhs` at the same precedence to support right
                // associative operators.
                let third = parse_expression(ctx, iter, binop.precedence())?;

                lhs = Expression::Conditional {
                    // NOTE: Placeholder type; actual type is assigned during
                    // type checking semantic pass.
                    ty: Type::Int,
                    cond: Box::new(lhs),
                    second: Box::new(second),
                    third: Box::new(third),
                };
            }
            binop => {
                // Parse the right-hand side at a higher precedence to enforce
                // left associativity.
                let rhs = parse_expression(ctx, iter, binop.precedence() + 1)?;

                lhs = Expression::Binary {
                    // NOTE: Placeholder type; actual type is assigned during
                    // type checking semantic pass.
                    ty: Type::Int,
                    op: binop,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                    token,
                };
            }
        }

        next = iter.peek().map(Result::as_ref).transpose()?;
    }

    Ok(lhs)
}

/// Parses an optional _AST_ expression from a `Token` iterator.
///
/// # Errors
///
/// Returns an error if a token is invalid or the token sequence does not form
/// a valid optional _AST_ expression.
fn parse_opt_expression<'a, I: Iterator<Item = Result<Token<'a>>>>(
    ctx: &Context<'_>,
    iter: &mut std::iter::Peekable<I>,
    end_token: TokenType<'_>,
) -> Result<Option<Expression<'a>>> {
    if let Some(token) = iter.peek().map(Result::as_ref).transpose()? {
        if token.ty == end_token {
            // NOTE: Not consuming `end_token`.
            Ok(None)
        } else {
            Ok(Some(parse_expression(ctx, iter, 0)?))
        }
    } else {
        Err(fmt_err!(
            ctx.program,
            "expected '{end_token}' or '<expr>' at end of input"
        ))
    }
}

/// Parses an _AST_ expression or sub-expression (factor) from a `Token`
/// iterator.
///
/// # Errors
///
/// Returns an error if a token is invalid or the token sequence does not form
/// a valid _AST_ expression or sub-expression.
fn parse_factor<'a, I: Iterator<Item = Result<Token<'a>>>>(
    ctx: &Context<'_>,
    iter: &mut std::iter::Peekable<I>,
) -> Result<Expression<'a>> {
    if let Some(token) = iter.next() {
        let token = token?;

        match token.ty {
            TokenType::Constant(v) => {
                if let Some(tok) = iter.peek().map(Result::as_ref).transpose()?
                    && let TokenType::Operator(OperatorKind::Increment | OperatorKind::Decrement) =
                        tok.ty
                {
                    let tok_str = format!("{tok:?}");
                    let line_content = ctx.from_src(tok.location.line_span);

                    let err_msg = if tok.ty == TokenType::Operator(OperatorKind::Increment) {
                        "lvalue required as increment operand"
                    } else {
                        "lvalue required as decrement operand"
                    };

                    Err(fmt_token_err!(
                        tok.location.file_path.display(),
                        tok.location.line,
                        tok.location.col,
                        tok_str,
                        tok_str.len() - 1,
                        line_content,
                        "{err_msg}"
                    ))
                } else {
                    Ok(Expression::Constant(v))
                }
            }
            TokenType::Ident(s) => {
                if let Some(tok) = iter.peek().map(Result::as_ref).transpose()? {
                    match &tok.ty {
                        TokenType::Operator(OperatorKind::Increment | OperatorKind::Decrement) => {
                            let unop = ty_to_unop(&tok.ty).expect(
                                "expected postfix increment or decrement when parsing factor",
                            );

                            // Consume the postfix increment/decrement operator.
                            let tok = iter.next();

                            return Ok(Expression::Unary {
                                // NOTE: Placeholder type; actual type is
                                // assigned during type checking semantic pass.
                                ty: Type::Int,
                                op: unop,
                                expr: Box::new(Expression::Var {
                                    // NOTE: Placeholder type; actual type is
                                    // assigned during type checking semantic
                                    // pass.
                                    ty: Type::Int,
                                    ident: (s.to_string(), token),
                                }),
                                is_prefix: false,
                                token: tok
                                    .expect("next token should be present")
                                    .expect("next token should be ok"),
                            });
                        }
                        TokenType::LParen => {
                            // Consume the "(" token.
                            let _ = iter.next();

                            let args = parse_arguments(ctx, iter)?;
                            expect_token(ctx, iter, TokenType::RParen)?;

                            return Ok(Expression::FnCall {
                                // NOTE: Placeholder type; actual type is
                                // assigned during type checking semantic pass.
                                ty: Type::Int,
                                ident: (s.to_string(), token),
                                args,
                            });
                        }
                        _ => {}
                    }
                }

                Ok(Expression::Var {
                    // NOTE: Placeholder type; actual type is assigned during
                    // type checking semantic pass.
                    ty: Type::Int,
                    ident: (s.to_string(), token),
                })
            }
            TokenType::Operator(
                OperatorKind::BitNot
                | OperatorKind::Minus
                | OperatorKind::LogNot
                | OperatorKind::Increment
                | OperatorKind::Decrement,
            ) => {
                let unop = ty_to_unop(&token.ty)
                    .expect("expected prefix unary operator when parsing factor");

                // Recursively parse the operand of the unary operator.
                let inner = parse_factor(ctx, iter)?;

                if let UnaryOperator::Increment | UnaryOperator::Decrement = unop
                    && !matches!(inner, Expression::Var { .. })
                {
                    let tok_str = format!("{token:?}");
                    let line_content = ctx.from_src(token.location.line_span);

                    let err_msg = if matches!(unop, UnaryOperator::Increment) {
                        "lvalue required as increment operand"
                    } else {
                        "lvalue required as decrement operand"
                    };

                    return Err(fmt_token_err!(
                        token.location.file_path.display(),
                        token.location.line,
                        token.location.col,
                        tok_str,
                        tok_str.len() - 1,
                        line_content,
                        "{err_msg}"
                    ));
                }

                Ok(Expression::Unary {
                    // NOTE: Placeholder type; actual type is assigned during
                    // type checking semantic pass.
                    ty: Type::Int,
                    op: unop,
                    expr: Box::new(inner),
                    is_prefix: true,
                    token,
                })
            }
            TokenType::LParen => {
                if let Some(tok) = iter.peek().map(Result::as_ref).transpose()?
                    && is_type(&tok.ty)
                {
                    let ty = parse_type(ctx, iter)?;

                    expect_token(ctx, iter, TokenType::RParen)?;

                    let expr = parse_factor(ctx, iter)?;

                    return Ok(Expression::Cast {
                        ty,
                        expr: Box::new(expr),
                    });
                }

                // Recursively parse the parenthesized expression.
                let inner = parse_expression(ctx, iter, 0)?;

                expect_token(ctx, iter, TokenType::RParen)?;

                if let Some(tok) = iter.peek().map(Result::as_ref).transpose()?
                    && let TokenType::Operator(OperatorKind::Increment | OperatorKind::Decrement) =
                        tok.ty
                {
                    let unop = ty_to_unop(&tok.ty).expect(
                        "expected postfix increment or decrement when parsing parenthesized expression"
                    );

                    // Consume the postfix increment/decrement operator.
                    let token = iter
                        .next()
                        .expect("next token should be present")
                        .expect("next token should be ok");

                    if let Expression::Var { .. } = inner {
                        Ok(Expression::Unary {
                            // NOTE: Placeholder type; actual type is assigned
                            // during type checking semantic pass.
                            ty: Type::Int,
                            op: unop,
                            expr: Box::new(inner),
                            is_prefix: false,
                            token,
                        })
                    } else {
                        let tok_str = format!("{token:?}");
                        let line_content = ctx.from_src(token.location.line_span);

                        let err_msg = if matches!(unop, UnaryOperator::Increment) {
                            "lvalue required as increment operand"
                        } else {
                            "lvalue required as decrement operand"
                        };

                        Err(fmt_token_err!(
                            token.location.file_path.display(),
                            token.location.line,
                            token.location.col,
                            tok_str,
                            tok_str.len() - 1,
                            line_content,
                            "{err_msg}"
                        ))
                    }
                } else {
                    Ok(inner)
                }
            }
            t => {
                let tok_str = format!("{t:?}");
                let line_content = ctx.from_src(token.location.line_span);

                let err_msg = if t == TokenType::RParen {
                    format!("expected expression before '{tok_str}' token")
                } else {
                    format!("unexpected token '{tok_str}' in expression")
                };

                Err(fmt_token_err!(
                    token.location.file_path.display(),
                    token.location.line,
                    token.location.col,
                    tok_str,
                    tok_str.len() - 1,
                    line_content,
                    "{err_msg}"
                ))
            }
        }
    } else {
        Err(fmt_err!(ctx.program, "expected '<factor>' at end of input"))
    }
}

/// Parses an _AST_ argument list from a `Token` iterator.
///
/// # Errors
///
/// Returns an error if a token is invalid or the token sequence does not form
/// a valid _AST_ argument list.
fn parse_arguments<'a, I: Iterator<Item = Result<Token<'a>>>>(
    ctx: &Context<'_>,
    iter: &mut std::iter::Peekable<I>,
) -> Result<Vec<Expression<'a>>> {
    let mut args = vec![];

    if let Some(token) = iter.peek().map(Result::as_ref).transpose()? {
        if token.ty != TokenType::RParen {
            let expr = parse_expression(ctx, iter, 0)?;
            args.push(expr);

            while let Some(token) = iter.peek().map(Result::as_ref).transpose()?
                && token.ty == TokenType::Comma
            {
                // Consume the "," token.
                let _ = iter.next();

                let expr = parse_expression(ctx, iter, 0)?;
                args.push(expr);
            }
        }

        Ok(args)
    } else {
        Err(fmt_err!(
            ctx.program,
            "expected ')' or '<expr>' at end of input"
        ))
    }
}

/// Parses an identifier from a `Token` iterator.
///
/// # Errors
///
/// Returns an error if a token is invalid or the token sequence does not form
/// a valid identifier.
fn parse_ident<'a, I: Iterator<Item = Result<Token<'a>>>>(
    ctx: &Context<'_>,
    iter: &mut std::iter::Peekable<I>,
) -> Result<(String, Token<'a>)> {
    if let Some(token) = iter.next() {
        let token = token?;

        match token.ty {
            TokenType::Ident(s) => Ok((s.to_string(), token)),
            t => {
                let tok_str = format!("{t:?}");
                let line_content = ctx.from_src(token.location.line_span);

                Err(fmt_token_err!(
                    token.location.file_path.display(),
                    token.location.line,
                    token.location.col,
                    tok_str,
                    tok_str.len() - 1,
                    line_content,
                    "expected identifier"
                ))
            }
        }
    } else {
        Err(fmt_err!(
            ctx.program,
            "expected '<identifier>' at end of input"
        ))
    }
}

/// Parses an _AST_ type from a `Token` iterator.
///
/// # Errors
///
/// Returns an error if a token is invalid or the token sequence does not form
/// a valid _AST_ type.
fn parse_type<'a, I: Iterator<Item = Result<Token<'a>>>>(
    ctx: &Context<'_>,
    iter: &mut std::iter::Peekable<I>,
) -> Result<Type> {
    let mut types = vec![];

    while let Some(token) = iter.peek().map(Result::as_ref).transpose()? {
        if is_type(&token.ty) {
            types.push(*token);

            // Consume the "type" specifier.
            let _ = iter.next();
        } else {
            break;
        }
    }

    if types.is_empty() {
        if let Some(token) = iter.peek().map(Result::as_ref).transpose()? {
            let tok_str = format!("{token:?}");
            let line_content = ctx.from_src(token.location.line_span);

            return Err(fmt_token_err!(
                token.location.file_path.display(),
                token.location.line,
                token.location.col,
                tok_str,
                tok_str.len() - 1,
                line_content,
                "unknown type name '{tok_str}'"
            ));
        } else {
            return Err(fmt_err!(ctx.program, "expected '<type>' at end of input"));
        }
    }

    let mut is_signed = false;
    let mut is_unsigned = false;
    let mut is_int = false;
    let mut is_long = false;
    let mut is_double = false;

    for token in types {
        match token.ty {
            TokenType::Keyword(Reserved::Signed) => {
                if is_signed {
                    let tok_str = format!("{token:?}");
                    let line_content = ctx.from_src(token.location.line_span);

                    return Err(fmt_token_err!(
                        token.location.file_path.display(),
                        token.location.line,
                        token.location.col,
                        tok_str,
                        tok_str.len() - 1,
                        line_content,
                        "duplicate 'signed'"
                    ));
                }

                if is_unsigned || is_double {
                    let tok_str = format!("{token:?}");
                    let line_content = ctx.from_src(token.location.line_span);

                    return Err(fmt_token_err!(
                        token.location.file_path.display(),
                        token.location.line,
                        token.location.col,
                        tok_str,
                        tok_str.len() - 1,
                        line_content,
                        "two or more data types in declaration specifiers"
                    ));
                }

                is_signed = true;
            }
            TokenType::Keyword(Reserved::Unsigned) => {
                if is_unsigned {
                    let tok_str = format!("{token:?}");
                    let line_content = ctx.from_src(token.location.line_span);

                    return Err(fmt_token_err!(
                        token.location.file_path.display(),
                        token.location.line,
                        token.location.col,
                        tok_str,
                        tok_str.len() - 1,
                        line_content,
                        "duplicate 'unsigned'"
                    ));
                }

                if is_signed || is_double {
                    let tok_str = format!("{token:?}");
                    let line_content = ctx.from_src(token.location.line_span);

                    return Err(fmt_token_err!(
                        token.location.file_path.display(),
                        token.location.line,
                        token.location.col,
                        tok_str,
                        tok_str.len() - 1,
                        line_content,
                        "two or more data types in declaration specifiers"
                    ));
                }

                is_unsigned = true;
            }
            TokenType::Keyword(Reserved::Int) => {
                if is_int || is_double {
                    let tok_str = format!("{token:?}");
                    let line_content = ctx.from_src(token.location.line_span);

                    return Err(fmt_token_err!(
                        token.location.file_path.display(),
                        token.location.line,
                        token.location.col,
                        tok_str,
                        tok_str.len() - 1,
                        line_content,
                        "two or more data types in declaration specifiers"
                    ));
                }

                is_int = true;
            }
            TokenType::Keyword(Reserved::Long) => {
                if is_long || is_double {
                    let tok_str = format!("{token:?}");
                    let line_content = ctx.from_src(token.location.line_span);

                    return Err(fmt_token_err!(
                        token.location.file_path.display(),
                        token.location.line,
                        token.location.col,
                        tok_str,
                        tok_str.len() - 1,
                        line_content,
                        "two or more data types in declaration specifiers"
                    ));
                }

                is_long = true;
            }
            TokenType::Keyword(Reserved::Double) => {
                if is_signed || is_unsigned || is_int || is_long || is_double {
                    let tok_str = format!("{token:?}");
                    let line_content = ctx.from_src(token.location.line_span);

                    return Err(fmt_token_err!(
                        token.location.file_path.display(),
                        token.location.line,
                        token.location.col,
                        tok_str,
                        tok_str.len() - 1,
                        line_content,
                        "two or more data types in declaration specifiers"
                    ));
                }

                is_double = true;
            }
            _ => unreachable!(),
        }
    }

    if is_double {
        return Ok(Type::Double);
    }

    Ok(match (is_unsigned, is_long) {
        (true, false) => Type::UInt,
        (true, true) => Type::ULong,
        (false, true) => Type::Long,
        (false, false) => Type::Int,
    })
}

/// Advance the `Token` iterator if it matches the expected token type.
///
/// # Errors
///
/// Returns an error if the next token is invalid or does not match the
/// expected type.
fn expect_token<'a, I: Iterator<Item = Result<Token<'a>>>>(
    ctx: &Context<'_>,
    iter: &mut std::iter::Peekable<I>,
    expected: TokenType<'_>,
) -> Result<()> {
    if let Some(token) = iter.peek().map(Result::as_ref).transpose()? {
        if token.ty == expected {
            // Consume the expected token.
            let _ = iter.next();

            return Ok(());
        } else {
            let tok_str = format!("{token:?}");
            let line_content = ctx.from_src(token.location.line_span);

            return Err(fmt_token_err!(
                token.location.file_path.display(),
                token.location.line,
                token.location.col,
                tok_str,
                tok_str.len() - 1,
                line_content,
                "expected '{expected:?}', but found '{tok_str}'"
            ));
        }
    }

    Err(fmt_err!(
        ctx.program,
        "expected '{:?}' at end of input",
        expected
    ))
}

/// Converts a token type to a `UnaryOperator`, returning `None` if it is not
/// applicable.
const fn ty_to_unop(ty: &TokenType<'_>) -> Option<UnaryOperator> {
    match ty {
        TokenType::Operator(OperatorKind::BitNot) => Some(UnaryOperator::Complement),
        TokenType::Operator(OperatorKind::Minus) => Some(UnaryOperator::Negate),
        TokenType::Operator(OperatorKind::LogNot) => Some(UnaryOperator::Not),
        TokenType::Operator(OperatorKind::Increment) => Some(UnaryOperator::Increment),
        TokenType::Operator(OperatorKind::Decrement) => Some(UnaryOperator::Decrement),
        _ => None,
    }
}

/// Converts a token type to a `BinaryOperator`, returning `None` if it is not
/// applicable.
const fn ty_to_binop(ty: &TokenType<'_>) -> Option<BinaryOperator> {
    match ty {
        TokenType::Operator(OperatorKind::Plus) => Some(BinaryOperator::Add),
        TokenType::Operator(OperatorKind::Minus) => Some(BinaryOperator::Subtract),
        TokenType::Operator(OperatorKind::Asterisk) => Some(BinaryOperator::Multiply),
        TokenType::Operator(OperatorKind::Division) => Some(BinaryOperator::Divide),
        TokenType::Operator(OperatorKind::Remainder) => Some(BinaryOperator::Modulo),
        TokenType::Operator(OperatorKind::Ampersand) => Some(BinaryOperator::BitAnd),
        TokenType::Operator(OperatorKind::BitOr) => Some(BinaryOperator::BitOr),
        TokenType::Operator(OperatorKind::BitXor) => Some(BinaryOperator::BitXor),
        TokenType::Operator(OperatorKind::ShiftLeft) => Some(BinaryOperator::ShiftLeft),
        TokenType::Operator(OperatorKind::ShiftRight) => Some(BinaryOperator::ShiftRight),
        TokenType::Operator(OperatorKind::LogAnd) => Some(BinaryOperator::LogAnd),
        TokenType::Operator(OperatorKind::LogOr) => Some(BinaryOperator::LogOr),
        TokenType::Operator(OperatorKind::Eq) => Some(BinaryOperator::Eq),
        TokenType::Operator(OperatorKind::NotEq) => Some(BinaryOperator::NotEq),
        TokenType::Operator(OperatorKind::LessThan) => Some(BinaryOperator::OrdLess),
        TokenType::Operator(OperatorKind::LessThanEq) => Some(BinaryOperator::OrdLessEq),
        TokenType::Operator(OperatorKind::GreaterThan) => Some(BinaryOperator::OrdGreater),
        TokenType::Operator(OperatorKind::GreaterThanEq) => Some(BinaryOperator::OrdGreaterEq),
        TokenType::Operator(OperatorKind::Assign) => Some(BinaryOperator::Assign),
        TokenType::Operator(OperatorKind::AssignPlus) => Some(BinaryOperator::AssignAdd),
        TokenType::Operator(OperatorKind::AssignMinus) => Some(BinaryOperator::AssignSubtract),
        TokenType::Operator(OperatorKind::AssignAsterisk) => Some(BinaryOperator::AssignMultiply),
        TokenType::Operator(OperatorKind::AssignDivision) => Some(BinaryOperator::AssignDivide),
        TokenType::Operator(OperatorKind::AssignRemainder) => Some(BinaryOperator::AssignModulo),
        TokenType::Operator(OperatorKind::AssignAmpersand) => Some(BinaryOperator::AssignBitAnd),
        TokenType::Operator(OperatorKind::AssignBitOr) => Some(BinaryOperator::AssignBitOr),
        TokenType::Operator(OperatorKind::AssignBitXor) => Some(BinaryOperator::AssignBitXor),
        TokenType::Operator(OperatorKind::AssignShiftLeft) => Some(BinaryOperator::AssignShiftLeft),
        TokenType::Operator(OperatorKind::AssignShiftRight) => {
            Some(BinaryOperator::AssignShiftRight)
        }
        TokenType::Question => Some(BinaryOperator::Conditional),
        _ => None,
    }
}

/// Returns `true` if `ty` represents a valid _C_ data type.
const fn is_type(ty: &TokenType<'_>) -> bool {
    matches!(
        ty,
        TokenType::Keyword(
            Reserved::Int
                | Reserved::Long
                | Reserved::Double
                | Reserved::Unsigned
                | Reserved::Signed
        )
    )
}

/// Returns `true` if `ty` represents a valid _C_ specifier.
const fn is_specifier(ty: &TokenType<'_>) -> bool {
    is_type(ty) || matches!(ty, TokenType::Keyword(Reserved::Static | Reserved::Extern))
}
