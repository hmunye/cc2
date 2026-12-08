//! Abstract Syntax Tree
//!
//! Compiler pass that parses a stream of tokens into an abstract syntax tree
//! (_AST_).

use std::fmt;

use crate::compiler::frontend::lexer::{OperatorKind, Reserved, Token, TokenType};

use crate::compiler::frontend::types::ConstantValue;
use crate::{Context, Result, fmt_err, fmt_token_err};

/// Abstract Syntax Tree (_AST_).
#[derive(Debug)]
pub struct AST<'a> {
    pub program: Function<'a>,
}

impl fmt::Display for AST<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Program")?;
        self.program.fmt_with_indent(f, 2)
    }
}

/// _AST_ function.
#[derive(Debug)]
pub struct Function<'a> {
    pub ty: Type,
    pub ident: (String, Token<'a>),
    pub body: Statement,
}

impl Function<'_> {
    fn fmt_with_indent(&self, f: &mut fmt::Formatter<'_>, indent: usize) -> fmt::Result {
        let pad = "  ".repeat(indent);
        let param = "void";

        writeln!(f, "{pad}{} {:?}({param})", self.ty, self.ident.0)?;

        self.body.fmt_with_indent(f, indent + 2)?;

        Ok(())
    }
}

/// _AST_ statement.
#[derive(Debug)]
pub enum Statement {
    Return(Expression),
}

impl Statement {
    fn fmt_with_indent(&self, f: &mut fmt::Formatter<'_>, indent: usize) -> fmt::Result {
        let pad = "  ".repeat(indent);

        match self {
            Statement::Return(expr) => {
                writeln!(f, "{pad}Return {expr}")
            }
        }
    }
}

/// _AST_ expression.
#[derive(Debug, Clone)]
pub enum Expression {
    Constant(ConstantValue),
    Unary {
        op: UnaryOperator,
        expr: Box<Expression>,
        is_prefix: bool,
    },
    Binary {
        op: BinaryOperator,
        lhs: Box<Expression>,
        rhs: Box<Expression>,
    },
}

impl fmt::Display for Expression {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Expression::Constant(v) => write!(f, "{}({v})", v.ty()),
            Expression::Unary {
                op,
                expr,
                is_prefix,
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
        }
    }
}

/// _AST_ unary operator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOperator {
    Complement,
    Negate,
    Not,
}

impl fmt::Display for UnaryOperator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let op = match self {
            UnaryOperator::Complement => "~",
            UnaryOperator::Negate => "-",
            UnaryOperator::Not => "!",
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
}

impl BinaryOperator {
    /// Returns the operator's precedence, with higher values indicating
    /// tighter binding.
    pub const fn precedence(self) -> u8 {
        match self {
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
        };

        write!(f, "{op}")
    }
}

/// _AST_ type specifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Type {
    Int,
}

impl<'a> TryFrom<Token<'a>> for Type {
    type Error = Token<'a>;

    fn try_from(token: Token<'a>) -> std::result::Result<Self, Self::Error> {
        match token.ty {
            TokenType::Keyword(Reserved::Int) => Ok(Self::Int),
            _ => Err(token),
        }
    }
}

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Type::Int => write!(f, "Int"),
        }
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
) -> Result<AST<'a>> {
    parse_program(ctx, iter)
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
    let f = parse_function(ctx, &mut iter)?;

    if iter.next().is_some() {
        return Err(fmt_err!(ctx.program, "expected end of input"));
    }

    Ok(AST { program: f })
}

/// Parses an _AST_ function from a `Token` iterator.
///
/// # Errors
///
/// Returns an error if a token is invalid or the token sequence does not form
/// a valid _AST_ function.
fn parse_function<'a, I: Iterator<Item = Result<Token<'a>>>>(
    ctx: &Context<'_>,
    iter: &mut std::iter::Peekable<I>,
) -> Result<Function<'a>> {
    let ty = parse_type(ctx, iter)?;
    let (ident, token) = parse_ident(ctx, iter)?;

    expect_token(ctx, iter, TokenType::LParen)?;
    expect_token(ctx, iter, TokenType::Keyword(Reserved::Void))?;
    expect_token(ctx, iter, TokenType::RParen)?;

    expect_token(ctx, iter, TokenType::LBrace)?;

    let body = parse_statement(ctx, iter)?;

    expect_token(ctx, iter, TokenType::RBrace)?;

    Ok(Function {
        ty,
        ident: (ident, token),
        body,
    })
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
) -> Result<Statement> {
    if let Some(token) = iter.peek().map(Result::as_ref).transpose()? {
        match token.ty {
            TokenType::Keyword(Reserved::Return) => {
                // Consume the "return" token.
                let _ = iter.next();

                let expr = parse_expression(ctx, iter, 0)?;
                expect_token(ctx, iter, TokenType::Semicolon)?;

                Ok(Statement::Return(expr))
            }
            _ => todo!(),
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
) -> Result<Expression> {
    let mut lhs = parse_factor(ctx, iter)?;
    let mut next = iter.peek().map(Result::as_ref).transpose()?;

    while let Some(token) = next {
        let Some(op) = ty_to_binop(&token.ty) else {
            break;
        };

        if op.precedence() < min_precedence {
            break;
        }

        // Consume the peeked token.
        let _ = iter
            .next()
            .expect("next token should be present")
            .expect("next token should be ok");

        // Parse the right-hand side at a higher precedence to enforce
        // left associativity.
        let rhs = parse_expression(ctx, iter, op.precedence() + 1)?;

        lhs = Expression::Binary {
            op,
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
        };

        next = iter.peek().map(Result::as_ref).transpose()?;
    }

    Ok(lhs)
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
) -> Result<Expression> {
    if let Some(token) = iter.next() {
        let token = token?;

        match token.ty {
            TokenType::Constant(v) => Ok(Expression::Constant(v)),
            TokenType::Operator(
                OperatorKind::BitNot | OperatorKind::Minus | OperatorKind::LogNot,
            ) => {
                let unop = ty_to_unop(&token.ty)
                    .expect("expected prefix unary operator when parsing factor");

                // Recursively parse the operand of the unary operator.
                let inner = parse_factor(ctx, iter)?;

                Ok(Expression::Unary {
                    op: unop,
                    expr: Box::new(inner),
                    is_prefix: true,
                })
            }
            TokenType::LParen => {
                // Recursively parse the parenthesized expression.
                let inner = parse_expression(ctx, iter, 0)?;

                expect_token(ctx, iter, TokenType::RParen)?;

                Ok(inner)
            }
            t => {
                let tok_str = format!("{t:?}");
                let line_content = ctx.from_src(token.loc.line_span);

                let err_msg = if t == TokenType::RParen {
                    format!("expected expression before '{tok_str}' token")
                } else {
                    format!("unexpected token '{tok_str}' in expression")
                };

                Err(fmt_token_err!(
                    token.loc.file_path.display(),
                    token.loc.line,
                    token.loc.col,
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
                let line_content = ctx.from_src(token.loc.line_span);

                Err(fmt_token_err!(
                    token.loc.file_path.display(),
                    token.loc.line,
                    token.loc.col,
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
    if let Some(token) = iter.next().transpose()? {
        let ty = match Type::try_from(token) {
            Ok(ty) => ty,
            Err(t) => {
                let tok_str = format!("{t:?}");
                let line_content = ctx.from_src(token.loc.line_span);

                return Err(fmt_token_err!(
                    token.loc.file_path.display(),
                    token.loc.line,
                    token.loc.col,
                    tok_str,
                    tok_str.len() - 1,
                    line_content,
                    "unknown type name '{tok_str}'"
                ));
            }
        };

        Ok(ty)
    } else {
        Err(fmt_err!(ctx.program, "expected '<type>' at end of input"))
    }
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
            let line_content = ctx.from_src(token.loc.line_span);

            return Err(fmt_token_err!(
                token.loc.file_path.display(),
                token.loc.line,
                token.loc.col,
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
        _ => None,
    }
}
