# cc2

Tiny C Compiler (_C17_)

> [!WARNING]  
> This project is experimental and not intended for production use.

> [!NOTE]
> Currently targets `gas_x86-64_linux` and System V AMD64 ABI. Additional architectures, assemblers, and ABIs may be supported in the future.

[![MIT Licensed](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/hmunye/cc2/blob/main/LICENSE)
[![Dependency Status](https://deps.rs/repo/github/hmunye/cc2/status.svg)](https://deps.rs/repo/github/hmunye/cc2)

## Compiler Features

- **Types:** `int`, `long`, `signed`, `unsigned`, `double`, `void` (function parameter)
- **Functions:** Definitions and declarations
- **Declarations:** Local and global variables, block scoping, shadowing, `extern` and `static` linkage, static and automatic storage duration
- **Statements:** `return`, `if`/`else`, `goto`, labels, compound statements, `for`, `do`/`while`, `break`, `continue`, `switch`/`case`/`default`, empty statements (`;`)
- **Expressions:**
  - **Unary:** `-`, `!`, `~`, `++`, `--`
  - **Arithmetic:** `+`, `-`, `*`, `/`, `%`
  - **Bitwise:** `&`, `|`, `^`, `<<`, `>>`
  - **Logical:** `&&`, `||`
  - **Comparison:** `<`, `<=`, `>`, `>=`, `==`, `!=`
  - **Assignment:** `=`, `+=`, `-=`, `*=`, `/=`, `%=`, `&=`, `|=`, `^=`, `<<=`, `>>=`
  - **Other:** Conditional (`?:`) operator, function calls, integer constants, variables.

## Testing

Compiler is tested against an external test suite: [nlsandler/writing-a-c-compiler-tests/](https://github.com/nlsandler/writing-a-c-compiler-tests).

## Quick Start

Clone the repository and build the project:

```bash
git clone https://github.com/hmunye/cc2.git
cd cc2
cargo build --release
```

Display the available command-line options:

```bash
./target/release/cc2 --help
```

Alternatively, install the compiler using Cargo:

```bash
cargo install --path .
cc2 --help
```

### Example: `hello_world.c`

1. Compile the source file with `cc2`, using `-p` to preprocess using `cpp`:

```bash
./target/release/cc2 hello_world.c -p
```

2. Assemble, link, and run the executable:

```bash
gcc hello_world.s -o hello_world
./hello_world
```

## License

This project is licensed under the [MIT License].

[MIT License]: https://github.com/hmunye/cc2/blob/main/LICENSE

## References

- [Writing a C Compiler](https://norasandler.com/book/)
- [C17 Standard Draft](https://www.open-std.org/jtc1/sc22/wg14/www/docs/n2310.pdf)
- [System V x86-64 ABI](https://gitlab.com/x86-psABIs/x86-64-ABI)
- [Intel x86-64 ISA](https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html)
