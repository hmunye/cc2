//! Lexical Analysis
//!
//! Compiler pass that tokenizes a _C_ translation unit.

use std::ffi::{c_double, c_int, c_long, c_uint, c_ulong};
use std::fmt;
use std::path::Path;
use std::range::Range;

use crate::compiler::frontend::types::ConstantValue;
use crate::{Context, Result, fmt_token_err, report_token_warn};

/// Reserved keyword defined by the _C17_ standard.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Reserved {
    Int,
    Long,
    Double,
    Void,
    Return,
    If,
    Else,
    Goto,
    Do,
    While,
    For,
    Break,
    Continue,
    Switch,
    Case,
    Default,
    Static,
    Extern,
    Signed,
    Unsigned,
}

impl Reserved {
    const fn as_str(self) -> &'static str {
        match self {
            Reserved::Int => "int",
            Reserved::Long => "long",
            Reserved::Double => "double",
            Reserved::Void => "void",
            Reserved::Return => "return",
            Reserved::If => "if",
            Reserved::Else => "else",
            Reserved::Goto => "goto",
            Reserved::Do => "do",
            Reserved::While => "while",
            Reserved::For => "for",
            Reserved::Break => "break",
            Reserved::Continue => "continue",
            Reserved::Switch => "switch",
            Reserved::Case => "case",
            Reserved::Default => "default",
            Reserved::Static => "static",
            Reserved::Extern => "extern",
            Reserved::Signed => "signed",
            Reserved::Unsigned => "unsigned",
        }
    }

    fn contains(s: &str) -> Option<Self> {
        match s {
            "int" => Some(Reserved::Int),
            "long" => Some(Reserved::Long),
            "double" => Some(Reserved::Double),
            "void" => Some(Reserved::Void),
            "return" => Some(Reserved::Return),
            "if" => Some(Reserved::If),
            "else" => Some(Reserved::Else),
            "goto" => Some(Reserved::Goto),
            "do" => Some(Reserved::Do),
            "while" => Some(Reserved::While),
            "for" => Some(Reserved::For),
            "break" => Some(Reserved::Break),
            "continue" => Some(Reserved::Continue),
            "switch" => Some(Reserved::Switch),
            "case" => Some(Reserved::Case),
            "default" => Some(Reserved::Default),
            "static" => Some(Reserved::Static),
            "extern" => Some(Reserved::Extern),
            "signed" => Some(Reserved::Signed),
            "unsigned" => Some(Reserved::Unsigned),
            _ => None,
        }
    }
}

impl fmt::Display for Reserved {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "keyword({:?})", self.as_str())
    }
}

impl fmt::Debug for Reserved {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Operator symbol defined by the _C17_ standard.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum OperatorKind {
    /// `~` - bitwise NOT
    BitNot,
    /// `-` - subtraction or negation
    Minus,
    /// `--` – decrement
    Decrement,
    /// `+` - addition or unary identity
    Plus,
    /// `++` – increment
    Increment,
    /// `*` – multiplication or dereference
    Asterisk,
    /// `/` – division
    Division,
    /// `%` – remainder
    Remainder,
    /// `&` – bitwise AND or address‑of
    Ampersand,
    /// `|` – bitwise OR
    BitOr,
    /// `^` – bitwise XOR
    BitXor,
    /// `<<` – bitwise left shift
    ShiftLeft,
    /// `>>` – bitwise right shift
    ShiftRight,
    /// `!` – logical NOT
    LogNot,
    /// `&&` – logical AND
    LogAnd,
    /// `||` – logical OR
    LogOr,
    /// `==` – equality
    Eq,
    /// `!=` – inequality
    NotEq,
    /// `<` – less‑than
    LessThan,
    /// `>` – greater‑than
    GreaterThan,
    /// `<=` – less‑than or equal
    LessThanEq,
    /// `>=` – greater‑than or equal
    GreaterThanEq,
    /// `=` – simple assignment
    Assign,
    /// `+=` – add‑and‑assign
    AssignPlus,
    /// `-=` – sub‑and‑assign
    AssignMinus,
    /// `*=` – mul‑and‑assign
    AssignAsterisk,
    /// `/=` – div‑and‑assign
    AssignDivision,
    /// `%=` – rem‑and‑assign
    AssignRemainder,
    /// `&=` – and‑and‑assign
    AssignAmpersand,
    /// `|=` – or‑and‑assign
    AssignBitOr,
    /// `^=` – xor‑and‑assign
    AssignBitXor,
    /// `<<=` – shift‑left‑and‑assign
    AssignShiftLeft,
    /// `>>=` – shift‑right‑and‑assign
    AssignShiftRight,
}

impl fmt::Display for OperatorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OperatorKind::BitNot => write!(f, "op('~')"),
            OperatorKind::Minus => write!(f, "op('-')"),
            OperatorKind::Decrement => write!(f, "op('--')"),
            OperatorKind::Plus => write!(f, "op('+')"),
            OperatorKind::Increment => write!(f, "op('++')"),
            OperatorKind::Asterisk => write!(f, "op('*')"),
            OperatorKind::Division => write!(f, "op('/')"),
            OperatorKind::Remainder => write!(f, "op('%')"),
            OperatorKind::Ampersand => write!(f, "op('&')"),
            OperatorKind::BitOr => write!(f, "op('|')"),
            OperatorKind::BitXor => write!(f, "op('^')"),
            OperatorKind::ShiftLeft => write!(f, "op('<<')"),
            OperatorKind::ShiftRight => write!(f, "op('>>')"),
            OperatorKind::LogNot => write!(f, "op('!')"),
            OperatorKind::LogAnd => write!(f, "op('&&')"),
            OperatorKind::LogOr => write!(f, "op('||')"),
            OperatorKind::Eq => write!(f, "op('==')"),
            OperatorKind::NotEq => write!(f, "op('!=')"),
            OperatorKind::LessThan => write!(f, "op('<')"),
            OperatorKind::GreaterThan => write!(f, "op('>')"),
            OperatorKind::LessThanEq => write!(f, "op('<=')"),
            OperatorKind::GreaterThanEq => write!(f, "op('>=')"),
            OperatorKind::Assign => write!(f, "op('=')"),
            OperatorKind::AssignPlus => write!(f, "op('+=')"),
            OperatorKind::AssignMinus => write!(f, "op('-=')"),
            OperatorKind::AssignAsterisk => write!(f, "op('*=')"),
            OperatorKind::AssignDivision => write!(f, "op('/=')"),
            OperatorKind::AssignRemainder => write!(f, "op('%=')"),
            OperatorKind::AssignAmpersand => write!(f, "op('&=')"),
            OperatorKind::AssignBitOr => write!(f, "op('|=')"),
            OperatorKind::AssignBitXor => write!(f, "op('^=')"),
            OperatorKind::AssignShiftLeft => write!(f, "op('<<=')"),
            OperatorKind::AssignShiftRight => write!(f, "op('>>=')"),
        }
    }
}

impl fmt::Debug for OperatorKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OperatorKind::BitNot => write!(f, "~"),
            OperatorKind::Minus => write!(f, "-"),
            OperatorKind::Decrement => write!(f, "--"),
            OperatorKind::Plus => write!(f, "+"),
            OperatorKind::Increment => write!(f, "++"),
            OperatorKind::Asterisk => write!(f, "*"),
            OperatorKind::Division => write!(f, "/"),
            OperatorKind::Remainder => write!(f, "%"),
            OperatorKind::Ampersand => write!(f, "&"),
            OperatorKind::BitOr => write!(f, "|"),
            OperatorKind::BitXor => write!(f, "^"),
            OperatorKind::ShiftLeft => write!(f, "<<"),
            OperatorKind::ShiftRight => write!(f, ">>"),
            OperatorKind::LogNot => write!(f, "!"),
            OperatorKind::LogAnd => write!(f, "&&"),
            OperatorKind::LogOr => write!(f, "||"),
            OperatorKind::Eq => write!(f, "=="),
            OperatorKind::NotEq => write!(f, "!="),
            OperatorKind::LessThan => write!(f, "<"),
            OperatorKind::GreaterThan => write!(f, ">"),
            OperatorKind::LessThanEq => write!(f, "<="),
            OperatorKind::GreaterThanEq => write!(f, ">="),
            OperatorKind::Assign => write!(f, "="),
            OperatorKind::AssignPlus => write!(f, "+="),
            OperatorKind::AssignMinus => write!(f, "-="),
            OperatorKind::AssignAsterisk => write!(f, "*="),
            OperatorKind::AssignDivision => write!(f, "/="),
            OperatorKind::AssignRemainder => write!(f, "%="),
            OperatorKind::AssignAmpersand => write!(f, "&="),
            OperatorKind::AssignBitOr => write!(f, "|="),
            OperatorKind::AssignBitXor => write!(f, "^="),
            OperatorKind::AssignShiftLeft => write!(f, "<<="),
            OperatorKind::AssignShiftRight => write!(f, ">>="),
        }
    }
}

/// Lexical token that can be emitted.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum TokenType<'a> {
    /// Reserved keyword defined by the _C17_ standard.
    Keyword(Reserved),
    /// User-defined identifier.
    Ident(&'a str),
    /// Constant value.
    Constant(ConstantValue),
    /// Operator token.
    Operator(OperatorKind),
    /// Opening parenthesis (`(`).
    LParen,
    /// Closing parenthesis (`)`).
    RParen,
    /// Opening brace (`{`).
    LBrace,
    /// Closing brace (`}`).
    RBrace,
    /// Statement terminator (`;`).
    Semicolon,
    /// Question mark (`?`).
    Question,
    /// Colon (`:`).
    Colon,
    /// `,`.
    Comma,
}

impl fmt::Display for TokenType<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TokenType::Keyword(kw) => fmt::Display::fmt(kw, f),
            TokenType::Ident(i) => write!(f, "ident({i:?})"),
            TokenType::Constant(v) => write!(f, "constant(\"{v}\")"),
            TokenType::Operator(op) => fmt::Display::fmt(op, f),
            TokenType::LParen => write!(f, "'('"),
            TokenType::RParen => write!(f, "')'"),
            TokenType::LBrace => write!(f, "'{{'"),
            TokenType::RBrace => write!(f, "'}}'"),
            TokenType::Semicolon => write!(f, "';'"),
            TokenType::Question => write!(f, "'?'"),
            TokenType::Colon => write!(f, "':'"),
            TokenType::Comma => write!(f, "','"),
        }
    }
}

impl fmt::Debug for TokenType<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TokenType::Keyword(kw) => fmt::Debug::fmt(kw, f),
            TokenType::Ident(i) => write!(f, "{i}"),
            TokenType::Constant(v) => fmt::Debug::fmt(v, f),
            TokenType::Operator(op) => fmt::Debug::fmt(op, f),
            TokenType::LParen => write!(f, "("),
            TokenType::RParen => write!(f, ")"),
            TokenType::LBrace => write!(f, "{{"),
            TokenType::RBrace => write!(f, "}}"),
            TokenType::Semicolon => write!(f, ";"),
            TokenType::Question => write!(f, "?"),
            TokenType::Colon => write!(f, ":"),
            TokenType::Comma => write!(f, ","),
        }
    }
}

/// Source location of an emitted token.
#[derive(Debug, Clone, Copy)]
pub struct Location {
    pub file_path: &'static Path,
    /// Byte range within the source line occupied by this token.
    pub line_span: Range<usize>,
    pub line: usize,
    pub col: usize,
}

impl fmt::Display for Location {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}:{}", self.file_path.display(), self.line, self.col)
    }
}

/// Lexical token with its source location and type.
#[derive(Clone, Copy)]
pub struct Token<'a> {
    pub location: Location,
    pub ty: TokenType<'a>,
}

impl fmt::Display for Token<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}\t\t{}", self.location, self.ty)
    }
}

impl fmt::Debug for Token<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.ty)
    }
}

/// Lazily emits lexical tokens from a _C_ translation unit.
#[derive(Debug)]
pub struct Lexer<'a> {
    ctx: &'a Context<'a>,
    cur: usize,
    /// Byte index of the next newline character (`\n`) of the current line.
    line_end: usize,
    /// Byte index immediately following the most recent newline character
    /// (`\n`).
    bol: usize,
    line: usize,
}

impl<'a> Lexer<'a> {
    /// Creates a new `Lexer`.
    ///
    /// Does **not** support universal character names (only _ASCII_
    /// characters).
    pub const fn new(ctx: &'a Context<'_>) -> Self {
        Self {
            ctx,
            cur: 0,
            line_end: 0,
            bol: 0,
            line: 1,
        }
    }

    /// Consumes an identifier or keyword (starting with an _ASCII_ letter or
    /// `_`), returning the corresponding token.
    fn consume_ident(&mut self) -> Token<'a> {
        let col = self.col();
        let token_start = self.cur;

        while self.has_next() && (self.first().is_ascii_alphanumeric() || self.first() == b'_') {
            self.cur += 1;
        }

        let token = self.ctx.from_src(Range::from(token_start..self.cur));

        Reserved::contains(token).map_or_else(
            || Token {
                ty: TokenType::Ident(token),
                location: self.token_location(col),
            },
            |kw| Token {
                ty: TokenType::Keyword(kw),
                location: self.token_location(col),
            },
        )
    }

    /// Consumes a constant, returning the corresponding token.
    ///
    /// # Errors
    ///
    /// Returns an error if the constant has an invalid suffix or cannot be
    /// parsed.
    fn consume_constant(&mut self) -> Result<Token<'a>> {
        let col = self.col();
        let token_start = self.cur;

        while self.has_next() && self.first().is_ascii_digit() {
            self.cur += 1;
        }

        if matches!(self.first(), b'.' | b'e' | b'E') {
            return self.consume_floating_point_constant(col, token_start);
        }

        if (self.first().is_ascii_alphabetic() || self.first() == b'_') && !self.is_valid_suffix() {
            let const_len = self.cur - token_start;
            let const_end = self.cur;

            while self.has_next() && (self.first().is_ascii_alphabetic() || self.first() == b'_') {
                self.cur += 1;
            }

            let suffix = self.ctx.from_src(Range::from(const_end..self.cur));
            let line_content = self.ctx.from_src(Range::from(self.bol..self.line_end));

            return Err(fmt_token_err!(
                self.ctx.in_path.display(),
                self.line,
                col + const_len,
                suffix,
                suffix.len() - 1,
                line_content,
                "invalid suffix '{suffix}' on integer constant"
            ));
        }

        let token = self.ctx.from_src(Range::from(token_start..self.cur));

        let invalid_suffix = |this: &mut Self, suffix_start: usize| {
            let suffix_len = suffix_start - token_start;

            while this.has_next() && (this.first().is_ascii_alphabetic() || this.first() == b'_') {
                this.cur += 1;
            }

            let suffix = this.ctx.from_src(Range::from(suffix_start..this.cur));
            let line_content = this.ctx.from_src(Range::from(this.bol..this.line_end));

            fmt_token_err!(
                this.ctx.in_path.display(),
                this.line,
                col + suffix_len,
                suffix,
                suffix.len() - 1,
                line_content,
                "invalid suffix '{suffix}' on integer constant"
            )
        };

        let i = match self.first() {
            b'l' | b'L' => {
                self.cur += 1;

                if self.has_next()
                    && (self.first().is_ascii_alphabetic() || self.first() == b'_')
                    && !matches!(self.first(), b'u' | b'U')
                {
                    return Err(invalid_suffix(self, self.cur - 1));
                }

                if self.has_next() && matches!(self.first(), b'u' | b'U') {
                    self.cur += 1;

                    if self.has_next()
                        && (self.first().is_ascii_alphabetic() || self.first() == b'_')
                    {
                        return Err(invalid_suffix(self, self.cur - 2));
                    }

                    let Ok(i) = token.parse::<c_ulong>() else {
                        return Err(fmt_token_err!(
                            self.ctx.in_path.display(),
                            self.line,
                            col,
                            token,
                            token.len() - 1,
                            self.ctx.from_src(Range::from(self.bol..self.line_end)),
                            "integer constant is too large for type `long` (64-bit unsigned)"
                        ));
                    };

                    ConstantValue::ULong(i)
                } else {
                    let Ok(i) = token.parse::<c_long>() else {
                        return Err(fmt_token_err!(
                            self.ctx.in_path.display(),
                            self.line,
                            col,
                            token,
                            token.len() - 1,
                            self.ctx.from_src(Range::from(self.bol..self.line_end)),
                            "integer constant is too large for type `long` (64-bit signed)"
                        ));
                    };

                    ConstantValue::Long(i)
                }
            }
            b'u' | b'U' => {
                self.cur += 1;

                if self.has_next()
                    && (self.first().is_ascii_alphabetic() || self.first() == b'_')
                    && !matches!(self.first(), b'l' | b'L')
                {
                    return Err(invalid_suffix(self, self.cur - 1));
                }

                if self.has_next() && matches!(self.first(), b'l' | b'L') {
                    self.cur += 1;

                    if self.has_next()
                        && (self.first().is_ascii_alphabetic() || self.first() == b'_')
                    {
                        return Err(invalid_suffix(self, self.cur - 2));
                    }

                    let Ok(i) = token.parse::<c_ulong>() else {
                        return Err(fmt_token_err!(
                            self.ctx.in_path.display(),
                            self.line,
                            col,
                            token,
                            token.len() - 1,
                            self.ctx.from_src(Range::from(self.bol..self.line_end)),
                            "integer constant is too large for type `long` (64-bit unsigned)"
                        ));
                    };

                    ConstantValue::ULong(i)
                } else {
                    match token.parse::<c_uint>() {
                        Ok(i) => ConstantValue::UInt(i),
                        Err(_) => match token.parse::<c_ulong>() {
                            Ok(l) => ConstantValue::ULong(l),
                            Err(_) => {
                                return Err(fmt_token_err!(
                                    self.ctx.in_path.display(),
                                    self.line,
                                    col,
                                    token,
                                    token.len() - 1,
                                    self.ctx.from_src(Range::from(self.bol..self.line_end)),
                                    "integer constant is too large for type `long` (64-bit unsigned)"
                                ));
                            }
                        },
                    }
                }
            }
            _ => match token.parse::<c_int>() {
                Ok(i) => ConstantValue::Int(i),
                Err(_) => match token.parse::<c_long>() {
                    Ok(l) => ConstantValue::Long(l),
                    Err(_) => {
                        return Err(fmt_token_err!(
                            self.ctx.in_path.display(),
                            self.line,
                            col,
                            token,
                            token.len() - 1,
                            self.ctx.from_src(Range::from(self.bol..self.line_end)),
                            "integer constant is too large for type `long` (64-bit signed)"
                        ));
                    }
                },
            },
        };

        Ok(Token {
            ty: TokenType::Constant(i),
            location: self.token_location(col),
        })
    }

    /// Consumes a floating-point constant, returning the corresponding token.
    ///
    /// # Errors
    ///
    /// Returns an error if the constant has an invalid suffix or cannot be
    /// parsed.
    fn consume_floating_point_constant(
        &mut self,
        col: usize,
        token_start: usize,
    ) -> Result<Token<'a>> {
        if self.first() == b'.' {
            self.cur += 1;

            while self.has_next() && self.first().is_ascii_digit() {
                self.cur += 1;
            }
        }

        if matches!(self.first(), b'e' | b'E') {
            self.cur += 1;

            if matches!(self.first(), b'+' | b'-') {
                self.cur += 1;
            }

            let exp_start = self.cur;

            while self.has_next() && self.first().is_ascii_digit() {
                self.cur += 1;
            }

            if self.cur == exp_start {
                let token = self.ctx.from_src(Range::from(token_start..self.cur));

                return Err(fmt_token_err!(
                    self.ctx.in_path.display(),
                    self.line,
                    col,
                    token,
                    token.len() - 1,
                    self.ctx.from_src(Range::from(self.bol..self.line_end)),
                    "exponent has no digits"
                ));
            }
        }

        if self.first().is_ascii_alphabetic() || matches!(self.first(), b'_' | b'.') {
            let const_len = self.cur - token_start;
            let const_end = self.cur;

            while self.has_next() && (self.first().is_ascii_alphabetic() || self.first() == b'_') {
                self.cur += 1;
            }

            let suffix = self.ctx.from_src(Range::from(const_end..self.cur));
            let line_content = self.ctx.from_src(Range::from(self.bol..self.line_end));

            return Err(fmt_token_err!(
                self.ctx.in_path.display(),
                self.line,
                col + const_len,
                suffix,
                suffix.len() - 1,
                line_content,
                "invalid suffix '{suffix}' on floating constant"
            ));
        }

        let token = self.ctx.from_src(Range::from(token_start..self.cur));

        let Ok(d) = token.parse::<c_double>() else {
            return Err(fmt_token_err!(
                self.ctx.in_path.display(),
                self.line,
                col,
                token,
                token.len() - 1,
                self.ctx.from_src(Range::from(self.bol..self.line_end)),
                "invalid floating constant"
            ));
        };

        if d.is_infinite() {
            report_token_warn!(
                self.ctx.in_path.display(),
                self.line,
                col,
                token,
                token.len() - 1,
                self.ctx.from_src(Range::from(self.bol..self.line_end)),
                "floating constant exceeds range of 'double'"
            );
        }

        if d == 0.0 && token.bytes().any(|b| matches!(b, b'1'..=b'9')) {
            report_token_warn!(
                self.ctx.in_path.display(),
                self.line,
                col,
                token,
                token.len() - 1,
                self.ctx.from_src(Range::from(self.bol..self.line_end)),
                "floating constant truncated to zero"
            );
        }

        Ok(Token {
            ty: TokenType::Constant(ConstantValue::Double(d)),
            location: self.token_location(col),
        })
    }

    /// Consumes a preprocessor line directive of the following form:
    ///
    /// ```text
    ///     # <decimal-line> SP* [ "<filename>" ] SP* [ <decimal-flag>... ]
    /// ```
    ///
    /// # Errors
    ///
    /// Returns an error if the line number cannot be parsed.
    fn consume_line_directive(&mut self) -> Result<()> {
        self.cur += 1;
        self.consume_whitespace();

        let line_token = self.consume_constant()?;
        let TokenType::Constant(line) = line_token.ty else {
            panic!("decimal-line should be an integer constant");
        };

        let line = line.as_c_long();
        debug_assert!(line >= 0);

        // Preprocessor prologue directive; skip the entire line.
        if line == 0 {
            while self.has_next() && self.first() != b'\n' {
                self.cur += 1;
            }

            self.consume_newline();

            return Ok(());
        }

        // Accounts for the `\n` that is consumed later.
        self.line = (line - 1) as usize;

        // NOTE: Currently don't parse [ "<filename>" ].
        //
        // NOTE: Currently don't parse [ <decimal-flag>... ].

        while self.has_next() && self.first() != b'\n' {
            self.cur += 1;
        }

        self.consume_newline();

        Ok(())
    }

    /// Consumes consecutive _ASCII_ whitespace characters, excluding `\n`.
    const fn consume_whitespace(&mut self) {
        while self.has_next() && matches!(self.first(), b'\t' | b'\x0C' | b'\r' | b' ') {
            self.cur += 1;
        }
    }

    /// Consumes a newline (`\n`) and advances to the start of the next line.
    const fn consume_newline(&mut self) {
        self.cur += 1;
        self.bol = self.cur;
        self.line += 1;

        let mut i = self.cur;
        while i < self.ctx.src.len() && self.ctx.src[i] != b'\n' {
            i += 1;
        }

        self.line_end = i;
    }

    /// Returns the source location of a token beginning at the given column.
    fn token_location(&self, col: usize) -> Location {
        Location {
            file_path: self.ctx.in_path,
            line: self.line,
            col,
            line_span: Range::from(self.bol..self.line_end),
        }
    }

    /// Returns the byte at the current cursor position without advancing it.
    ///
    /// # Panics
    ///
    /// Panics if the cursor is out of bounds.
    const fn first(&self) -> u8 {
        self.ctx.src[self.cur]
    }

    /// Returns `true` if the cursor is within the source bounds.
    const fn has_next(&self) -> bool {
        self.cur < self.ctx.src.len()
    }

    /// Returns the current column number (1-based).
    const fn col(&self) -> usize {
        self.cur - self.bol + 1
    }

    /// Returns `true` if the byte at the current cursor position represents a
    /// valid constant suffix.
    const fn is_valid_suffix(&self) -> bool {
        matches!(self.first(), b'l' | b'L' | b'u' | b'U')
    }
}

impl<'a> Iterator for Lexer<'a> {
    type Item = Result<Token<'a>>;

    fn next(&mut self) -> Option<Self::Item> {
        while self.has_next() {
            // Determine the end of the first source line (special case because
            // no `\n` has been consumed yet).
            if self.line_end == 0 {
                let mut i = 0;
                while i < self.ctx.src.len() && self.ctx.src[i] != b'\n' {
                    i += 1;
                }

                self.line_end = i;
            }

            let col = self.col();

            match self.first() {
                b'\n' => self.consume_newline(),
                b'\t' | b'\x0C' | b'\r' | b' ' => self.consume_whitespace(),
                b'0'..=b'9' => return Some(self.consume_constant()),
                b'a'..=b'z' | b'A'..=b'Z' | b'_' => return Some(Ok(self.consume_ident())),
                b'.' => {
                    return Some(self.consume_floating_point_constant(col, self.cur));
                }
                b'#' => {
                    if let Err(err) = self.consume_line_directive() {
                        return Some(Err(err));
                    }
                }
                b'~' => {
                    self.cur += 1;

                    return Some(Ok(Token {
                        ty: TokenType::Operator(OperatorKind::BitNot),
                        location: self.token_location(col),
                    }));
                }
                b'-' => {
                    self.cur += 1;

                    if self.has_next() && self.first() == b'-' {
                        self.cur += 1;

                        return Some(Ok(Token {
                            ty: TokenType::Operator(OperatorKind::Decrement),
                            location: self.token_location(col),
                        }));
                    } else if self.has_next() && self.first() == b'=' {
                        self.cur += 1;

                        return Some(Ok(Token {
                            ty: TokenType::Operator(OperatorKind::AssignMinus),
                            location: self.token_location(col),
                        }));
                    } else {
                        return Some(Ok(Token {
                            ty: TokenType::Operator(OperatorKind::Minus),
                            location: self.token_location(col),
                        }));
                    }
                }
                b'+' => {
                    self.cur += 1;

                    if self.has_next() && self.first() == b'+' {
                        self.cur += 1;

                        return Some(Ok(Token {
                            ty: TokenType::Operator(OperatorKind::Increment),
                            location: self.token_location(col),
                        }));
                    } else if self.has_next() && self.first() == b'=' {
                        self.cur += 1;

                        return Some(Ok(Token {
                            ty: TokenType::Operator(OperatorKind::AssignPlus),
                            location: self.token_location(col),
                        }));
                    } else {
                        return Some(Ok(Token {
                            ty: TokenType::Operator(OperatorKind::Plus),
                            location: self.token_location(col),
                        }));
                    }
                }
                b'*' => {
                    self.cur += 1;

                    if self.has_next() && self.first() == b'=' {
                        self.cur += 1;

                        return Some(Ok(Token {
                            ty: TokenType::Operator(OperatorKind::AssignAsterisk),
                            location: self.token_location(col),
                        }));
                    } else {
                        return Some(Ok(Token {
                            ty: TokenType::Operator(OperatorKind::Asterisk),
                            location: self.token_location(col),
                        }));
                    }
                }
                b'/' => {
                    self.cur += 1;

                    if self.has_next() && self.first() == b'=' {
                        self.cur += 1;

                        return Some(Ok(Token {
                            ty: TokenType::Operator(OperatorKind::AssignDivision),
                            location: self.token_location(col),
                        }));
                    } else {
                        return Some(Ok(Token {
                            ty: TokenType::Operator(OperatorKind::Division),
                            location: self.token_location(col),
                        }));
                    }
                }
                b'%' => {
                    self.cur += 1;

                    if self.has_next() && self.first() == b'=' {
                        self.cur += 1;

                        return Some(Ok(Token {
                            ty: TokenType::Operator(OperatorKind::AssignRemainder),
                            location: self.token_location(col),
                        }));
                    } else {
                        return Some(Ok(Token {
                            ty: TokenType::Operator(OperatorKind::Remainder),
                            location: self.token_location(col),
                        }));
                    }
                }
                b'&' => {
                    self.cur += 1;

                    if self.has_next() && self.first() == b'&' {
                        self.cur += 1;

                        return Some(Ok(Token {
                            ty: TokenType::Operator(OperatorKind::LogAnd),
                            location: self.token_location(col),
                        }));
                    } else if self.has_next() && self.first() == b'=' {
                        self.cur += 1;

                        return Some(Ok(Token {
                            ty: TokenType::Operator(OperatorKind::AssignAmpersand),
                            location: self.token_location(col),
                        }));
                    } else {
                        return Some(Ok(Token {
                            ty: TokenType::Operator(OperatorKind::Ampersand),
                            location: self.token_location(col),
                        }));
                    }
                }
                b'|' => {
                    self.cur += 1;

                    if self.has_next() && self.first() == b'|' {
                        self.cur += 1;

                        return Some(Ok(Token {
                            ty: TokenType::Operator(OperatorKind::LogOr),
                            location: self.token_location(col),
                        }));
                    } else if self.has_next() && self.first() == b'=' {
                        self.cur += 1;

                        return Some(Ok(Token {
                            ty: TokenType::Operator(OperatorKind::AssignBitOr),
                            location: self.token_location(col),
                        }));
                    } else {
                        return Some(Ok(Token {
                            ty: TokenType::Operator(OperatorKind::BitOr),
                            location: self.token_location(col),
                        }));
                    }
                }
                b'^' => {
                    self.cur += 1;

                    if self.has_next() && self.first() == b'=' {
                        self.cur += 1;

                        return Some(Ok(Token {
                            ty: TokenType::Operator(OperatorKind::AssignBitXor),
                            location: self.token_location(col),
                        }));
                    } else {
                        return Some(Ok(Token {
                            ty: TokenType::Operator(OperatorKind::BitXor),
                            location: self.token_location(col),
                        }));
                    }
                }
                b'<' => {
                    self.cur += 1;

                    if self.has_next() && self.first() == b'<' {
                        self.cur += 1;

                        if self.has_next() && self.first() == b'=' {
                            self.cur += 1;

                            return Some(Ok(Token {
                                ty: TokenType::Operator(OperatorKind::AssignShiftLeft),
                                location: self.token_location(col),
                            }));
                        } else {
                            return Some(Ok(Token {
                                ty: TokenType::Operator(OperatorKind::ShiftLeft),
                                location: self.token_location(col),
                            }));
                        }
                    } else if self.has_next() && self.first() == b'=' {
                        self.cur += 1;

                        return Some(Ok(Token {
                            ty: TokenType::Operator(OperatorKind::LessThanEq),
                            location: self.token_location(col),
                        }));
                    } else {
                        return Some(Ok(Token {
                            ty: TokenType::Operator(OperatorKind::LessThan),
                            location: self.token_location(col),
                        }));
                    }
                }
                b'>' => {
                    self.cur += 1;

                    if self.has_next() && self.first() == b'>' {
                        self.cur += 1;

                        if self.has_next() && self.first() == b'=' {
                            self.cur += 1;

                            return Some(Ok(Token {
                                ty: TokenType::Operator(OperatorKind::AssignShiftRight),
                                location: self.token_location(col),
                            }));
                        } else {
                            return Some(Ok(Token {
                                ty: TokenType::Operator(OperatorKind::ShiftRight),
                                location: self.token_location(col),
                            }));
                        }
                    } else if self.has_next() && self.first() == b'=' {
                        self.cur += 1;

                        return Some(Ok(Token {
                            ty: TokenType::Operator(OperatorKind::GreaterThanEq),
                            location: self.token_location(col),
                        }));
                    } else {
                        return Some(Ok(Token {
                            ty: TokenType::Operator(OperatorKind::GreaterThan),
                            location: self.token_location(col),
                        }));
                    }
                }
                b'!' => {
                    self.cur += 1;

                    if self.has_next() && self.first() == b'=' {
                        self.cur += 1;

                        return Some(Ok(Token {
                            ty: TokenType::Operator(OperatorKind::NotEq),
                            location: self.token_location(col),
                        }));
                    } else {
                        return Some(Ok(Token {
                            ty: TokenType::Operator(OperatorKind::LogNot),
                            location: self.token_location(col),
                        }));
                    }
                }
                b'=' => {
                    self.cur += 1;

                    if self.has_next() && self.first() == b'=' {
                        self.cur += 1;

                        return Some(Ok(Token {
                            ty: TokenType::Operator(OperatorKind::Eq),
                            location: self.token_location(col),
                        }));
                    } else {
                        return Some(Ok(Token {
                            ty: TokenType::Operator(OperatorKind::Assign),
                            location: self.token_location(col),
                        }));
                    }
                }
                b'(' => {
                    self.cur += 1;

                    return Some(Ok(Token {
                        ty: TokenType::LParen,
                        location: self.token_location(col),
                    }));
                }
                b')' => {
                    self.cur += 1;

                    return Some(Ok(Token {
                        ty: TokenType::RParen,
                        location: self.token_location(col),
                    }));
                }
                b'{' => {
                    self.cur += 1;

                    return Some(Ok(Token {
                        ty: TokenType::LBrace,
                        location: self.token_location(col),
                    }));
                }
                b'}' => {
                    self.cur += 1;

                    return Some(Ok(Token {
                        ty: TokenType::RBrace,
                        location: self.token_location(col),
                    }));
                }
                b';' => {
                    self.cur += 1;

                    return Some(Ok(Token {
                        ty: TokenType::Semicolon,
                        location: self.token_location(col),
                    }));
                }
                b'?' => {
                    self.cur += 1;

                    return Some(Ok(Token {
                        ty: TokenType::Question,
                        location: self.token_location(col),
                    }));
                }
                b':' => {
                    self.cur += 1;

                    return Some(Ok(Token {
                        ty: TokenType::Colon,
                        location: self.token_location(col),
                    }));
                }
                b',' => {
                    self.cur += 1;

                    return Some(Ok(Token {
                        ty: TokenType::Comma,
                        location: self.token_location(col),
                    }));
                }
                b => {
                    self.cur += 1;

                    let byte = format!("{}", b as char);
                    let line_content = self.ctx.from_src(Range::from(self.bol..self.line_end));

                    return Some(Err(fmt_token_err!(
                        self.ctx.in_path.display(),
                        self.line,
                        col,
                        byte,
                        0,
                        line_content,
                        "stray '{byte}' in program"
                    )));
                }
            }
        }

        None
    }
}
