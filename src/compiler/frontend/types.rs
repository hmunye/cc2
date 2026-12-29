use std::ffi::{c_int, c_long, c_uint, c_ulong};
use std::fmt;

use crate::compiler::frontend::lexer::{Reserved, Token, TokenType};

/// Type specifier.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Type {
    Int,
    Long,
    UInt,
    ULong,
    Fn { params: Vec<Type>, ret: Box<Type> },
}

impl Type {
    /// Returns the common `Type` between `self` and `ty`.
    pub fn common_type(self, ty: Type) -> Type {
        if self == ty {
            return self;
        }

        if self.size() == ty.size() {
            if self.is_signed() {
                return ty;
            } else {
                return self;
            }
        }

        if self.size() > ty.size() { self } else { ty }
    }

    /// Returns the size of the `Type` in bytes.
    pub fn size(&self) -> u32 {
        match self {
            Type::Int | Type::UInt => c_int::BITS / 8,
            Type::Long | Type::ULong => c_long::BITS / 8,
            Type::Fn { .. } => unreachable!(),
        }
    }

    /// Returns `true` if `self` is a signed integer type.
    pub const fn is_signed(&self) -> bool {
        matches!(self, Type::Int | Type::Long)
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
            Type::UInt => write!(f, "Unsigned Int"),
            Type::ULong => write!(f, "Unsigned Long"),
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
            Self::UInt(_) => Type::UInt,
            Self::ULong(_) => Type::ULong,
        }
    }

    pub const fn as_c_long(self) -> c_long {
        match self {
            Self::Int(i) => i as c_long,
            Self::Long(i) => i,
            Self::UInt(i) => i as c_long,
            Self::ULong(i) => i.cast_signed(),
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
