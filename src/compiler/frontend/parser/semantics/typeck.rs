//! Type Check Analysis
//!
//! Semantic analysis pass which performs type checking on expressions and
//! declarations within an _AST_.

use crate::compiler::frontend::ast::{
    AST, Block, BlockItem, Declaration, Expression, ForInit, Function, LabeledStatement, Statement,
};
use crate::compiler::frontend::parser::SymbolTable;
use crate::compiler::frontend::types::Type;
use crate::{Context, Result, fmt_token_err};

/// Performs semantic analysis on an _AST_, performs type checking on
/// expressions and declarations within each function scope.
///
/// # Errors
///
/// Returns an error if the _AST_ contains semantic violations.
pub fn type_resolution<'a>(
    mut ast: AST<'a>,
    ctx: &Context<'_>,
    sym: &SymbolTable,
) -> Result<AST<'a>> {
    for decl in &mut ast.program {
        resolve_declaration(decl, ctx, sym)?;
    }

    Ok(ast)
}

fn resolve_declaration(
    decl: &mut Declaration<'_>,
    ctx: &Context<'_>,
    sym: &SymbolTable,
) -> Result<()> {
    match decl {
        var @ Declaration::Var { .. } => resolve_variable(var, ctx, sym),
        Declaration::Fn(f) => resolve_function(f, ctx, sym),
    }
}

fn resolve_variable(var: &mut Declaration<'_>, ctx: &Context<'_>, sym: &SymbolTable) -> Result<()> {
    if let Declaration::Var {
        ty,
        ident: (ident, token),
        init,
    } = var
    {
        let entry = sym
            .get(ident)
            .expect("identifier should be in symbol table after symbol resolution");

        if &entry.ty != ty {
            let tok_str = format!("{token:?}");
            let line_content = ctx.from_src(token.loc.line_span);

            return Err(fmt_token_err!(
                token.loc.file_path.display(),
                token.loc.line,
                token.loc.col,
                tok_str,
                tok_str.len() - 1,
                line_content,
                "'{tok_str}' redeclared as different kind of symbol",
            ));
        }

        if let Some(init) = init {
            resolve_expression(init, ctx, sym)?;
        }
    }

    Ok(())
}

fn resolve_function(f: &mut Function<'_>, ctx: &Context<'_>, sym: &SymbolTable) -> Result<()> {
    let Function {
        ty,
        ident: (ident, token),
        body,
        ..
    } = f;

    let entry = sym
        .get(ident)
        .expect("identifier should be in symbol table after symbol resolution");

    if &entry.ty != ty {
        let tok_str = format!("{token:?}");
        let line_content = ctx.from_src(token.loc.line_span);

        return Err(fmt_token_err!(
            token.loc.file_path.display(),
            token.loc.line,
            token.loc.col,
            tok_str,
            tok_str.len() - 1,
            line_content,
            "'{tok_str}' redeclared as different kind of symbol",
        ));
    }

    if let Some(body) = body {
        resolve_block(body, ctx, sym)?;
    }

    Ok(())
}

fn resolve_block(block: &mut Block<'_>, ctx: &Context<'_>, sym: &SymbolTable) -> Result<()> {
    for item in &mut block.items {
        match item {
            BlockItem::Stmt(stmt) => resolve_statement(stmt, ctx, sym)?,
            BlockItem::Decl(decl) => resolve_declaration(decl, ctx, sym)?,
        }
    }

    Ok(())
}

fn resolve_statement(stmt: &mut Statement<'_>, ctx: &Context<'_>, sym: &SymbolTable) -> Result<()> {
    match stmt {
        Statement::Return(expr) | Statement::Expression(expr) => {
            *expr = resolve_expression(expr, ctx, sym)?;

            Ok(())
        }
        Statement::If {
            cond,
            then,
            opt_else,
        } => {
            *cond = resolve_expression(cond, ctx, sym)?;

            resolve_statement(then, ctx, sym)?;

            if let Some(stmt) = opt_else {
                resolve_statement(stmt, ctx, sym)?;
            }

            Ok(())
        }
        Statement::Compound(block) => resolve_block(block, ctx, sym),
        Statement::Label(label_stmt) => {
            let stmt = match label_stmt {
                LabeledStatement::Label { stmt, .. } | LabeledStatement::Default { stmt, .. } => {
                    stmt
                }
                LabeledStatement::Case { expr, stmt, .. } => {
                    *expr = resolve_expression(expr, ctx, sym)?;
                    stmt
                }
            };

            resolve_statement(stmt, ctx, sym)
        }
        Statement::While { cond, stmt, .. }
        | Statement::Do { stmt, cond, .. }
        | Statement::Switch { cond, stmt, .. } => {
            *cond = resolve_expression(cond, ctx, sym)?;
            resolve_statement(stmt, ctx, sym)
        }
        Statement::For {
            init,
            cond,
            post,
            stmt,
            ..
        } => {
            match &mut **init {
                ForInit::Decl(decl) => match decl {
                    Declaration::Var { .. } => {
                        resolve_variable(decl, ctx, sym)?;
                    }
                    Declaration::Fn(_) => panic!(
                        "`for` loop initial declaration should never contain a function declaration"
                    ),
                },
                ForInit::Expr(opt_init) => {
                    if let Some(init) = opt_init {
                        *init = resolve_expression(init, ctx, sym)?;
                    }
                }
            }

            if let Some(cond) = cond {
                *cond = resolve_expression(cond, ctx, sym)?;
            }

            if let Some(post) = post {
                *post = resolve_expression(post, ctx, sym)?;
            }

            resolve_statement(stmt, ctx, sym)
        }
        Statement::Goto { .. }
        | Statement::Break { .. }
        | Statement::Continue { .. }
        | Statement::Empty => Ok(()),
    }
}

fn resolve_expression<'a>(
    expr: &mut Expression<'a>,
    ctx: &Context<'_>,
    sym: &SymbolTable,
) -> Result<Expression<'a>> {
    match expr {
        Expression::Constant(_) => Ok(expr.clone()),
        Expression::Var {
            ident: (ident, token),
        } => {
            let entry = sym
                .get(ident)
                .expect("identifier should be in symbol table after symbol resolution");

            if matches!(entry.ty, Type::Fn { .. }) {
                let tok_str = format!("{token:?}");
                let line_content = ctx.from_src(token.loc.line_span);

                return Err(fmt_token_err!(
                    token.loc.file_path.display(),
                    token.loc.line,
                    token.loc.col,
                    tok_str,
                    tok_str.len() - 1,
                    line_content,
                    "incompatible integer conversion initialization",
                ));
            }

            Ok(expr.clone())
        }
        Expression::Unary { expr: e, .. } => {
            **e = resolve_expression(e, ctx, sym)?;

            Ok(expr.clone())
        }
        Expression::Binary { lhs, rhs, .. } => {
            **lhs = resolve_expression(lhs, ctx, sym)?;
            **rhs = resolve_expression(rhs, ctx, sym)?;

            Ok(expr.clone())
        }
        Expression::Assignment { lvalue, rvalue, .. } => {
            **lvalue = resolve_expression(lvalue, ctx, sym)?;
            **rvalue = resolve_expression(rvalue, ctx, sym)?;

            Ok(expr.clone())
        }
        Expression::Conditional {
            cond,
            second,
            third,
        } => {
            **cond = resolve_expression(cond, ctx, sym)?;
            **second = resolve_expression(second, ctx, sym)?;
            **third = resolve_expression(third, ctx, sym)?;

            Ok(expr.clone())
        }
        Expression::FnCall {
            ident: (ident, token),
            args,
        } => {
            let entry = sym
                .get(ident)
                .expect("identifier should be in symbol table after symbol resolution");

            if let Type::Fn { params, .. } = &entry.ty {
                let args_len = args.len();

                if params.len() != args_len {
                    let tok_str = format!("{token:?}");
                    let line_content = ctx.from_src(token.loc.line_span);

                    let msg = if args_len < params.len() {
                        format!(
                            "too few arguments to function '{tok_str}'; expected {}, have {args_len}",
                            params.len()
                        )
                    } else {
                        format!(
                            "too many arguments to function '{tok_str}'; expected {}, have {args_len}",
                            params.len()
                        )
                    };

                    return Err(fmt_token_err!(
                        token.loc.file_path.display(),
                        token.loc.line,
                        token.loc.col,
                        tok_str,
                        tok_str.len() - 1,
                        line_content,
                        "{msg}"
                    ));
                }

                for expr in args.iter_mut() {
                    *expr = resolve_expression(expr, ctx, sym)?;
                }

                Ok(expr.clone())
            } else {
                let tok_str = format!("{token:?}");
                let line_content = ctx.from_src(token.loc.line_span);

                Err(fmt_token_err!(
                    token.loc.file_path.display(),
                    token.loc.line,
                    token.loc.col,
                    tok_str,
                    tok_str.len() - 1,
                    line_content,
                    "called object '{tok_str}' is not a function",
                ))
            }
        }
    }
}
