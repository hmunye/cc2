use std::ffi::c_int;
use std::fmt;

use crate::compiler::frontend::lexer::{Reserved, Token, TokenType};

/// Type specifier.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Type {
    Int,
    Fn { params: Vec<Type>, ret: Box<Type> },
}

impl<'a> TryFrom<Token<'a>> for Type {
    type Error = Token<'a>;

    fn try_from(token: Token<'a>) -> Result<Self, Self::Error> {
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
            Type::Fn { .. } => write!(f, "Fn"),
        }
    }
}

/// Value of a _C_ constant.
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub enum ConstantValue {
    /// Signed 32-bit integer constant.
    Int(c_int),
}

impl ConstantValue {
    pub const fn ty(self) -> Type {
        match self {
            ConstantValue::Int(_) => Type::Int,
        }
    }

    pub const fn as_i64(self) -> i64 {
        match self {
            Self::Int(i) => i as i64,
        }
    }
}

impl fmt::Display for ConstantValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Int(i) => write!(f, "{i}"),
        }
    }
}
