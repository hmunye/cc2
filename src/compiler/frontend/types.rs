//! _C_ Types
//!
//! Types that correspond to _C_ type definitions (_C17_).

use std::ffi::c_int;
use std::fmt;

use crate::compiler::frontend::ast::Type;

/// Value of a _C_ constant.
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub enum ConstantValue {
    /// Signed 32-bit integer constant.
    Int(c_int),
}

impl ConstantValue {
    #[must_use]
    pub const fn ty(self) -> Type {
        match self {
            ConstantValue::Int(_) => Type::Int,
        }
    }

    #[must_use]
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
