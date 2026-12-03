//! Compiler Diagnostics
//!
//! Provides macros for reporting and formatting compiler diagnostics.

/// Prints an error diagnostic to `stderr`.
#[macro_export]
macro_rules! report_err {
    ($program:expr, $($arg:tt)+) => {{
        eprintln!("\x1b[1;1m{}\x1b[0m: \x1b[1;31merror:\x1b[0m {}", $program, format!($($arg)+));
    }};
}
