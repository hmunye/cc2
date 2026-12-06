//! Command-line Arguments
//!
//! Handles parsing and validation of command-line arguments.

use std::path::{Path, PathBuf};
use std::process;

use crate::report_err;

/// Compiler command-line arguments.
#[derive(Debug)]
pub struct Args {
    /// Name of the program.
    pub program: String,
    /// Specified compilation phase to terminate at.
    pub stage: String,
    /// Indicates if the input file should be preprocessed before compilation.
    pub preprocess: bool,
    /// Input file path.
    pub in_path: &'static Path,
    /// Output file path.
    pub out_path: PathBuf,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            program: String::default(),
            stage: String::default(),
            preprocess: Default::default(),
            in_path: Path::new(""),
            out_path: PathBuf::default(),
        }
    }
}

impl Args {
    /// Parses command-line arguments from `std::env::args()`. [Exits] on error
    /// with a non-zero status.
    ///
    /// [Exits]: std::process::exit
    ///
    /// # Panics
    ///
    /// Panics if a peeked argument could not be consumed.
    #[must_use]
    pub fn parse() -> Self {
        let mut args = Args::default();
        let mut env_args = std::env::args().peekable();

        args.program = env_args.next().unwrap_or_else(|| "cc2".into());

        while let Some(arg) = env_args.peek() {
            if arg.starts_with('-') {
                let flag_name = env_args
                    .next()
                    .expect("peeked argument and should be present");

                if let Some(flag) = PROGRAM_FLAGS
                    .iter()
                    .find(|flag| !flag_name.is_empty() && flag.names.contains(&flag_name.as_str()))
                {
                    match flag.names {
                        ["-s", "--stage"] => match env_args.peek().map(|s| &**s) {
                            Some("lex" | "ast" | "ir" | "mir" | "asm") => {
                                args.stage = env_args
                                    .next()
                                    .expect("peeked argument and should be present");
                            }
                            Some(s) => {
                                report_err!(&args.program, "invalid stage: '{s}'");
                                print_usage(&args.program);
                            }
                            None => {
                                report_err!(
                                    &args.program,
                                    "missing stage name after '-s'|'--stage'"
                                );
                                print_usage(&args.program);
                            }
                        },
                        ["-p", "--preprocess"] => args.preprocess = true,
                        ["-o", "--output"] => {
                            if let Some(path) = env_args.next() {
                                args.out_path = PathBuf::from(path);
                            } else {
                                report_err!(
                                    &args.program,
                                    "missing file path after '-o'|'--output'"
                                );
                                print_usage(&args.program);
                            }
                        }
                        _ => {
                            if let Some(run) = flag.run {
                                run(&args.program);
                            }
                        }
                    }
                } else {
                    report_err!(&args.program, "invalid flag: '{flag_name}'");
                    print_usage(&args.program);
                }
            } else if args.in_path.to_str() == Some("") {
                // NOTE: Leak the argument string to promote the path to
                // `'static`.
                args.in_path = Path::new(
                    env_args
                        .next()
                        .expect("peeked argument and should be present")
                        .leak(),
                );
            } else {
                report_err!(&args.program, "invalid argument: '{arg}'");
                print_usage(&args.program);
            }
        }

        if !args.in_path.exists() {
            report_err!(
                &args.program,
                "'{}': no such file or directory",
                args.in_path.display()
            );
            process::exit(1);
        }

        if args.in_path == args.out_path.as_path() {
            report_err!(
                &args.program,
                "input file '{}' is the same as output file",
                args.in_path.display()
            );
            process::exit(1);
        }

        if args.out_path.capacity() == 0 {
            args.out_path = args.in_path.with_extension("s");
        }

        args
    }
}

struct Flag {
    names: [&'static str; 2],
    description: &'static str,
    run: Option<fn(&str) -> !>,
}

const PROGRAM_FLAGS: &[Flag] = &[
    Flag {
        names: ["-s", "--stage"],
        description: "          stop after the specified compilation phase and display its output: 'lex', 'ast', 'ir', 'mir', or 'asm'.",
        run: None,
    },
    Flag {
        names: ["-o", "--output"],
        description: "         specify the output file; default is the input filename with '.s' extension.",
        run: None,
    },
    Flag {
        names: ["-p", "--preprocess"],
        description: "     run the GCC preprocessor (cpp) on the input file before compiling.",
        run: None,
    },
    Flag {
        names: ["-h", "--help"],
        description: "           print this summary.",
        run: Some(print_usage),
    },
    Flag {
        names: ["-v", "--version"],
        description: "        show version.",
        run: Some(print_version),
    },
];

fn print_usage(program: &str) -> ! {
    eprintln!("\x1b[1;1musage:\x1b[0m");
    eprintln!("      {program} [options] <infile>");
    eprintln!("\x1b[1;1moptions:\x1b[0m");

    for flag in PROGRAM_FLAGS {
        eprintln!("   {}{}", flag.names.join(", "), flag.description);
    }

    process::exit(1);
}

fn print_version(program: &str) -> ! {
    println!(
        "\x1b[1;1m{} - {}\x1b[0m",
        program,
        env!("CARGO_PKG_VERSION")
    );

    process::exit(0);
}
