use std::ffi::{c_double, c_int, c_long, c_uint, c_ulong};
use std::{fmt, mem};

use crate::compiler::frontend::lexer::{Reserved, Token, TokenType};

/// Type specifier.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Type {
    Int,
    Long,
    UInt,
    ULong,
    Double,
    Fn { params: Vec<Type>, ret: Box<Type> },
}

impl Type {
    /// Returns the common `Type` between `self` and `ty`.
    pub fn common_type(self, ty: Type) -> Type {
        if self == ty {
            return self;
        }

        if self == Type::Double || ty == Type::Double {
            return Type::Double;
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
    pub fn size(&self) -> usize {
        match self {
            Type::Int | Type::UInt => mem::size_of::<c_int>(),
            Type::Long | Type::ULong => mem::size_of::<c_long>(),
            Type::Double => mem::size_of::<c_double>(),
            Type::Fn { .. } => unreachable!(),
        }
    }

    /// Returns `true` if `self` is a signed integer type.
    pub const fn is_signed(&self) -> bool {
        matches!(self, Type::Int | Type::Long)
    }

    /// Returns `true` if `self` is an integer type.
    pub const fn is_integer(&self) -> bool {
        matches!(self, Type::Int | Type::Long | Type::UInt | Type::ULong)
    }
}

impl<'a> TryFrom<Token<'a>> for Type {
    type Error = Token<'a>;

    fn try_from(token: Token<'a>) -> Result<Self, Self::Error> {
        match token.ty {
            TokenType::Keyword(Reserved::Int) => Ok(Self::Int),
            TokenType::Keyword(Reserved::Long) => Ok(Self::Long),
            TokenType::Keyword(Reserved::Double) => Ok(Self::Double),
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
            Type::Double => write!(f, "Double"),
            Type::Fn { .. } => write!(f, "Fn"),
        }
    }
}

/// Value of a _C_ constant.
#[derive(Debug, Clone, Copy)]
pub enum ConstantValue {
    /// Signed 32-bit integer constant.
    Int(c_int),
    /// Signed 64-bit integer constant.
    Long(c_long),
    /// Unsigned 32-bit integer constant.
    UInt(c_uint),
    /// Unsigned 64-bit integer constant.
    ULong(c_ulong),
    /// Double-precision floating-point constant.
    Double(c_double),
}

impl ConstantValue {
    pub const fn ty(self) -> Type {
        match self {
            Self::Int(_) => Type::Int,
            Self::Long(_) => Type::Long,
            Self::UInt(_) => Type::UInt,
            Self::ULong(_) => Type::ULong,
            Self::Double(_) => Type::Double,
        }
    }

    pub const fn as_c_long(self) -> c_long {
        match self {
            Self::Int(i) => i as c_long,
            Self::Long(i) => i,
            Self::UInt(i) => i as c_long,
            Self::ULong(i) => i.cast_signed(),
            Self::Double(i) => i.to_bits().cast_signed(),
        }
    }
}

impl PartialEq for ConstantValue {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Int(l0), Self::Int(r0)) => l0 == r0,
            (Self::Long(l0), Self::Long(r0)) => l0 == r0,
            (Self::UInt(l0), Self::UInt(r0)) => l0 == r0,
            (Self::ULong(l0), Self::ULong(r0)) => l0 == r0,
            (Self::Double(l0), Self::Double(r0)) => l0.to_bits() == r0.to_bits(),
            _ => false,
        }
    }
}

impl Eq for ConstantValue {}

impl std::hash::Hash for ConstantValue {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        mem::discriminant(self).hash(state);

        match self {
            Self::Int(value) => value.hash(state),
            Self::Long(value) => value.hash(state),
            Self::UInt(value) => value.hash(state),
            Self::ULong(value) => value.hash(state),
            Self::Double(value) => value.to_bits().hash(state),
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
            Self::Double(i) => write!(f, "{i}"),
        }
    }
}
