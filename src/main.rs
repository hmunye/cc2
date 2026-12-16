//! Tiny C Compiler (_C17_)

mod args;
mod compiler;
mod diag;

use std::io::{self, Read, Write};
use std::path::Path;
use std::range::Range;
use std::{env, fs, process, str};

pub type Result<T> = std::result::Result<T, String>;

/// Information about the current compiler context.
#[derive(Debug)]
pub struct Context<'a> {
    /// Name of the program.
    pub program: &'a str,
    /// Input file path.
    pub in_path: &'static Path,
    /// Input file bytes.
    pub src: &'a [u8],
}

impl Context<'_> {
    /// Returns the UTF-8 representation for a range of input file bytes.
    ///
    /// # Panics
    ///
    /// Panics if the range does not produce valid UTF-8.
    #[must_use]
    pub fn from_src(&self, r: Range<usize>) -> &str {
        str::from_utf8(&self.src[r]).expect(
            "source contains ASCII only, so every in-bounds range should be a valid UTF-8 boundary",
        )
    }
}

fn main() {
    let args = args::Args::parse();

    let mut f = if args.preprocess {
        preprocess_source(&args).unwrap_or_else(|err| {
            eprintln!("{err}");
            process::exit(1);
        })
    } else {
        fs::File::open(args.in_path).unwrap_or_else(|err| {
            report_err!(
                &args.program,
                "failed to open file '{}': {err}",
                args.in_path.display()
            );
            process::exit(1);
        })
    };

    let metadata = f.metadata().unwrap_or_else(|err| {
        report_err!(&args.program, "failed to query input file: {err}");
        process::exit(1);
    });

    let mut src = Vec::with_capacity(metadata.len() as usize);
    f.read_to_end(&mut src).unwrap_or_else(|err| {
        report_err!(&args.program, "failed to read input file: {err}");
        process::exit(1);
    });

    let ctx = Context {
        program: &args.program,
        in_path: args.in_path,
        src: &src,
    };

    let lexer = compiler::frontend::Lexer::new(&ctx);

    match args.stage.as_str() {
        "lex" => {
            let mut error_found = false;

            for token in lexer {
                match token {
                    Ok(t) => println!("{t}"),
                    Err(err) => {
                        eprintln!("{err}");
                        error_found = true;
                    }
                }
            }

            if error_found {
                process::exit(1);
            }
        }
        "ast" => {
            let (ast, _) =
                compiler::frontend::parse_ast(&ctx, lexer.peekable()).unwrap_or_else(|err| {
                    eprintln!("{err}");
                    process::exit(1);
                });

            print!("{ast}");
        }
        "ir" => {
            let (ast, mut table) = compiler::frontend::parse_ast(&ctx, lexer.peekable())
                .unwrap_or_else(|err| {
                    eprintln!("{err}");
                    process::exit(1);
                });

            let ir = compiler::ir::generate_ir(&ast, &mut table);

            print!("{ir}");
        }
        "mir" => {
            let (ast, mut table) = compiler::frontend::parse_ast(&ctx, lexer.peekable())
                .unwrap_or_else(|err| {
                    eprintln!("{err}");
                    process::exit(1);
                });

            let ir = compiler::ir::generate_ir(&ast, &mut table);
            let mir = compiler::targets::x86_64::generate_mir(&ir, &table);

            print!("{mir}");
        }
        stage => {
            let (ast, mut table) = compiler::frontend::parse_ast(&ctx, lexer.peekable())
                .unwrap_or_else(|err| {
                    eprintln!("{err}");
                    process::exit(1);
                });

            let ir = compiler::ir::generate_ir(&ast, &mut table);
            let mir = compiler::targets::x86_64::generate_mir(&ir, &table);

            let writer: Box<dyn Write> = if stage == "asm" {
                Box::new(io::stdout().lock())
            } else {
                let f = fs::File::create(&args.out_path).unwrap_or_else(|err| {
                    report_err!(
                        &ctx.program,
                        "failed to create output file '{}': {err}",
                        ctx.in_path.display()
                    );
                    process::exit(1);
                });

                Box::new(f)
            };

            compiler::targets::x86_64::asm::gas_x86_64_linux::emit_assembly(&ctx, &mir, writer)
                .unwrap_or_else(|err| {
                    report_err!(args.program, "failed to emit assembly: {err}");
                    process::exit(1);
                });
        }
    }
}

/// Preprocesses a _C_ source file (e.g., expanding macros, handling include
/// directives, removing comments), returning a file handle.
///
/// # Errors
///
/// Returns an error if a temporary file cannot be opened or preprocessing
/// fails.
fn preprocess_source(args: &args::Args) -> Result<fs::File> {
    let tmp_dir = env::temp_dir();
    let tmp_path = tmp_dir
        .join(
            args.in_path
                .file_name()
                .unwrap_or_else(|| std::ffi::OsStr::new("input.c")),
        )
        .with_extension("i");

    let tmp_file = fs::File::options()
        .read(true)
        .write(true)
        .truncate(true)
        .create(true)
        .open(&tmp_path)
        .map_err(|err| {
            fmt_err!(
                args.program,
                "failed to open file '{}': {err}",
                tmp_path.display()
            )
        })?;

    let output = process::Command::new("cpp")
        .arg(args.in_path)
        .arg("-o")
        .arg(tmp_path)
        .output()
        .map_err(|err| {
            fmt_err!(
                args.program,
                "failed to preprocess file '{}': {err}",
                args.in_path.display()
            )
        })?;

    if !output.status.success() {
        return Err(fmt_err!(args.program, "{:?}", &output.stderr));
    }

    Ok(tmp_file)
}
