use std::ffi::{c_int, c_long, c_uint, c_ulong};
use std::fmt;

use crate::compiler::frontend::lexer::{Reserved, Token, TokenType};

/// Type specifier.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Type {
    Int,
    Long,
    Fn { params: Vec<Type>, ret: Box<Type> },
}

impl Type {
    /// Returns the common `Type` between `self` and `ty`.
    pub fn common_type(&self, ty: &Type) -> Type {
        match (self, &ty) {
            (Type::Int, Type::Int) => Type::Int,
            (Type::Int | Type::Long, Type::Long) | (Type::Long, Type::Int) => Type::Long,
            _ => panic!("no common type for {self:?} and {ty:?}"),
        }
    }
}

impl<'a> TryFrom<Token<'a>> for Type {
    type Error = Token<'a>;

    fn try_from(token: Token<'a>) -> Result<Self, Self::Error> {
        match token.ty {
            TokenType::Keyword(Reserved::Int) => Ok(Self::Int),
            TokenType::Keyword(Reserved::Long) => Ok(Self::Long),
            _ => Err(token),
        }
    }
}

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Type::Int => write!(f, "Int"),
            Type::Long => write!(f, "Long"),
            Type::Fn { .. } => write!(f, "Fn"),
        }
    }
}

/// Value of a _C_ constant.
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub enum ConstantValue {
    /// Signed 32-bit integer constant.
    Int(c_int),
    /// Signed 64-bit integer constant.
    Long(c_long),
    /// Unsigned 32-bit integer constant.
    UInt(c_uint),
    /// Unsigned 64-bit integer constant.
    ULong(c_ulong),
}

impl ConstantValue {
    pub const fn ty(self) -> Type {
        match self {
            Self::Int(_) => Type::Int,
            Self::Long(_) => Type::Long,
            _ => todo!(),
        }
    }

    pub const fn as_i64(self) -> i64 {
        match self {
            Self::Int(i) => i as i64,
            Self::Long(i) => i,
            _ => todo!(),
        }
    }
}

impl fmt::Display for ConstantValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Int(i) => write!(f, "{i}"),
            Self::Long(i) => write!(f, "{i}"),
            Self::UInt(i) => write!(f, "{i}"),
            Self::ULong(i) => write!(f, "{i}"),
        }
    }
}
