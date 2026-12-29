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

/// Prints a warning diagnostic corresponding to a token to `stderr`.
#[macro_export]
macro_rules! report_token_warn {
    ($file:expr, $line:expr, $col:expr, $token:expr, $marker_len:expr, $line_content:expr, $($arg:tt)+) => {{
        eprintln!(
            "\x1b[1;1m{}:{line}:{col}:\x1b[0m \x1b[1;35mwarning:\x1b[0m {}\n{:>5} | {:<10}\n{:>5} | \x1b[1;35m{:>col$}{}\x1b[0m",
            $file,
            format!($($arg)+),
            $line,
            $line_content,
            "",
            "^",
            "~".repeat($marker_len),
            line = $line,
            col = $col
        );
    }};
}

/// Formats an error diagnostic.
#[macro_export]
macro_rules! fmt_err {
    ($program:expr, $($arg:tt)+) => {{
        format!("\x1b[1;1m{}\x1b[0m: \x1b[1;31merror:\x1b[0m {}", $program, format!($($arg)+))
    }};
}

/// Formats an error diagnostic corresponding to a token.
#[macro_export]
macro_rules! fmt_token_err {
    ($file:expr, $line:expr, $col:expr, $token:expr, $marker_len:expr, $line_content:expr, $($arg:tt)+) => {{
        format!(
            "\x1b[1;1m{}:{line}:{col}:\x1b[0m \x1b[1;31merror:\x1b[0m {}\n{:>5} | {:<10}\n{:>5} | \x1b[1;31m{:>col$}{}\x1b[0m",
            $file,
            format!($($arg)+),
            $line,
            $line_content,
            "",
            "^",
            "~".repeat($marker_len),
            line = $line,
            col = $col
        )
    }};
}
