//! Tiny C Compiler (_C17_)

mod args;
mod diag;

fn main() {
    let args = args::Args::parse();

    println!("{args:?}");
}
