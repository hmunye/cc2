//! Type Check Analysis
//!
//! Semantic analysis pass which performs type checking on expressions and
//! declarations within an _AST_.

use crate::compiler::frontend::ast::{
    AST, BinaryOperator, Block, BlockItem, Declaration, Expression, ForInit, Function,
    LabeledStatement, Statement, StorageClass, UnaryOperator,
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
    table: &SymbolTable,
) -> Result<AST<'a>> {
    for decl in &mut ast.program {
        resolve_declaration(decl, ctx, table, true)?;
    }

    Ok(ast)
}

fn resolve_declaration(
    decl: &mut Declaration<'_>,
    ctx: &Context<'_>,
    table: &SymbolTable,
    is_file_scope: bool,
) -> Result<()> {
    match decl {
        var @ Declaration::Var { .. } => resolve_variable(var, ctx, table, is_file_scope),
        Declaration::Fn(f) => resolve_function(f, ctx, table),
    }
}

fn resolve_variable(
    var: &mut Declaration<'_>,
    ctx: &Context<'_>,
    table: &SymbolTable,
    is_file_scope: bool,
) -> Result<()> {
    if let Declaration::Var {
        specs,
        ident: (ident, token),
        init,
    } = var
    {
        if specs.storage == Some(StorageClass::Extern) && !is_file_scope && init.is_some() {
            let tok_str = format!("{token:?}");
            let line_content = ctx.from_src(token.location.line_span);

            return Err(fmt_token_err!(
                token.location.file_path.display(),
                token.location.line,
                token.location.col,
                tok_str,
                tok_str.len() - 1,
                line_content,
                "'{tok_str}' has both 'extern' and initializer",
            ));
        }

        let entry = table
            .get(ident)
            .expect("identifier should be in symbol table after symbol resolution");

        if entry.ty != specs.ty {
            let tok_str = format!("{token:?}");
            let line_content = ctx.from_src(token.location.line_span);

            return Err(fmt_token_err!(
                token.location.file_path.display(),
                token.location.line,
                token.location.col,
                tok_str,
                tok_str.len() - 1,
                line_content,
                "'{tok_str}' redeclared as different kind of symbol",
            ));
        }

        if let Some(init) = init {
            *init = resolve_expression(init, ctx, table)?.cast_to(entry.ty.clone());
        }
    }

    Ok(())
}

fn resolve_function(f: &mut Function<'_>, ctx: &Context<'_>, table: &SymbolTable) -> Result<()> {
    let Function {
        specs,
        ident: (ident, token),
        body,
        ..
    } = f;

    let entry = table
        .get(ident)
        .expect("identifier should be in symbol table after symbol resolution");

    if entry.ty != specs.ty {
        let tok_str = format!("{token:?}");
        let line_content = ctx.from_src(token.location.line_span);

        return Err(fmt_token_err!(
            token.location.file_path.display(),
            token.location.line,
            token.location.col,
            tok_str,
            tok_str.len() - 1,
            line_content,
            "'{tok_str}' redeclared as different kind of symbol",
        ));
    }

    if let Some(body) = body {
        resolve_block(body, ctx, table, ident)?;
    }

    Ok(())
}

fn resolve_block(
    block: &mut Block<'_>,
    ctx: &Context<'_>,
    table: &SymbolTable,
    fn_ident: &str,
) -> Result<()> {
    for item in &mut block.items {
        match item {
            BlockItem::Stmt(stmt) => resolve_statement(stmt, ctx, table, fn_ident)?,
            BlockItem::Decl(decl) => resolve_declaration(decl, ctx, table, false)?,
        }
    }

    Ok(())
}

fn resolve_statement(
    stmt: &mut Statement<'_>,
    ctx: &Context<'_>,
    table: &SymbolTable,
    fn_ident: &str,
) -> Result<()> {
    match stmt {
        Statement::Return(expr) | Statement::Expression(expr) => {
            *expr = resolve_expression(expr, ctx, table)?;

            let entry = table
                .get(fn_ident)
                .expect("identifier should be in symbol table after symbol resolution");

            if let Type::Fn { ret, .. } = &entry.ty {
                *expr = expr.clone().cast_to((**ret).clone());
            }

            Ok(())
        }
        Statement::If {
            cond,
            then,
            opt_else,
        } => {
            *cond = resolve_expression(cond, ctx, table)?;

            resolve_statement(then, ctx, table, fn_ident)?;

            if let Some(stmt) = opt_else {
                resolve_statement(stmt, ctx, table, fn_ident)?;
            }

            Ok(())
        }
        Statement::Compound(block) => resolve_block(block, ctx, table, fn_ident),
        Statement::Label(label_stmt) => {
            let stmt = match label_stmt {
                LabeledStatement::Label { stmt, .. } | LabeledStatement::Default { stmt, .. } => {
                    stmt
                }
                LabeledStatement::Case { expr, stmt, .. } => {
                    *expr = resolve_expression(expr, ctx, table)?;
                    stmt
                }
            };

            resolve_statement(stmt, ctx, table, fn_ident)
        }
        Statement::While { cond, stmt, .. }
        | Statement::Do { stmt, cond, .. }
        | Statement::Switch { cond, stmt, .. } => {
            *cond = resolve_expression(cond, ctx, table)?;
            resolve_statement(stmt, ctx, table, fn_ident)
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
                    Declaration::Var {
                        specs,
                        ident: (_, token),
                        ..
                    } => {
                        if specs.storage == Some(StorageClass::Static) {
                            let tok_str = format!("{token:?}");
                            let line_content = ctx.from_src(token.location.line_span);

                            return Err(fmt_token_err!(
                                token.location.file_path.display(),
                                token.location.line,
                                token.location.col,
                                tok_str,
                                tok_str.len() - 1,
                                line_content,
                                "declaration of static variable '{tok_str}' in 'for' loop initial declaration"
                            ));
                        }

                        resolve_variable(decl, ctx, table, false)?;
                    }
                    Declaration::Fn(_) => panic!(
                        "`for` loop initial declaration should never be a function declaration"
                    ),
                },
                ForInit::Expr(init) => {
                    if let Some(init) = init {
                        *init = resolve_expression(init, ctx, table)?;
                    }
                }
            }

            if let Some(cond) = cond {
                *cond = resolve_expression(cond, ctx, table)?;
            }

            if let Some(post) = post {
                *post = resolve_expression(post, ctx, table)?;
            }

            resolve_statement(stmt, ctx, table, fn_ident)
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
    table: &SymbolTable,
) -> Result<Expression<'a>> {
    match expr {
        Expression::Constant(_) => Ok(expr.clone()),
        Expression::Var {
            ty,
            ident: (ident, token),
        } => {
            let entry = table
                .get(ident)
                .expect("identifier should be in symbol table after symbol resolution");

            if matches!(entry.ty, Type::Fn { .. }) {
                let tok_str = format!("{token:?}");
                let line_content = ctx.from_src(token.location.line_span);

                return Err(fmt_token_err!(
                    token.location.file_path.display(),
                    token.location.line,
                    token.location.col,
                    tok_str,
                    tok_str.len() - 1,
                    line_content,
                    "incompatible integer conversion initialization",
                ));
            }

            *ty = entry.ty.clone();

            Ok(expr.clone())
        }
        Expression::Cast { expr: e, .. } => {
            **e = resolve_expression(e, ctx, table)?;

            Ok(expr.clone())
        }
        Expression::Unary {
            ty,
            op,
            expr: e,
            token,
            ..
        } => {
            **e = resolve_expression(e, ctx, table)?;

            if matches!(e.ty(), Type::Double) && matches!(op, UnaryOperator::Complement) {
                let tok_str = format!("{token:?}");
                let line_content = ctx.from_src(token.location.line_span);

                return Err(fmt_token_err!(
                    token.location.file_path.display(),
                    token.location.line,
                    token.location.col,
                    tok_str,
                    tok_str.len() - 1,
                    line_content,
                    "wrong type argument to bit-complement",
                ));
            }

            // NOTE: Assumes the placeholder type assigned to expressions is
            // `Type::Int`.
            if !matches!(op, UnaryOperator::Not) {
                *ty = e.ty();
            }

            Ok(expr.clone())
        }
        Expression::Binary {
            ty,
            op,
            lhs,
            rhs,
            token,
        } => {
            **lhs = resolve_expression(lhs, ctx, table)?;
            **rhs = resolve_expression(rhs, ctx, table)?;

            if matches!(
                op,
                BinaryOperator::Modulo
                    | BinaryOperator::BitAnd
                    | BinaryOperator::BitOr
                    | BinaryOperator::BitXor
                    | BinaryOperator::ShiftLeft
                    | BinaryOperator::ShiftRight
            ) && (matches!(lhs.ty(), Type::Double) || matches!(rhs.ty(), Type::Double))
            {
                let tok_str = format!("{token:?}");
                let line_content = ctx.from_src(token.location.line_span);

                let types = format!("have '{}' and '{}'", lhs.ty(), rhs.ty()).to_lowercase();

                return Err(fmt_token_err!(
                    token.location.file_path.display(),
                    token.location.line,
                    token.location.col,
                    tok_str,
                    tok_str.len() - 1,
                    line_content,
                    "invalid operands to binary {op} ({types})",
                ));
            }

            if matches!(op, BinaryOperator::LogAnd | BinaryOperator::LogOr) {
                *ty = Type::Int;
                return Ok(expr.clone());
            }

            if matches!(op, BinaryOperator::ShiftLeft | BinaryOperator::ShiftRight) {
                *ty = lhs.ty();
                return Ok(expr.clone());
            }

            let common_ty = lhs.ty().common_type(rhs.ty());

            **lhs = lhs.clone().cast_to(common_ty.clone());
            **rhs = rhs.clone().cast_to(common_ty.clone());

            match op {
                BinaryOperator::Add
                | BinaryOperator::Subtract
                | BinaryOperator::Multiply
                | BinaryOperator::Divide
                | BinaryOperator::Modulo
                | BinaryOperator::BitAnd
                | BinaryOperator::BitOr
                | BinaryOperator::BitXor => {
                    *ty = common_ty;
                }
                _ => {
                    *ty = Type::Int;
                }
            }

            Ok(expr.clone())
        }
        Expression::Assignment {
            ty, lvalue, rvalue, ..
        } => {
            **lvalue = resolve_expression(lvalue, ctx, table)?;

            let lval_ty = lvalue.ty();

            **rvalue = resolve_expression(rvalue, ctx, table)?.cast_to(lval_ty.clone());

            *ty = lval_ty;

            Ok(expr.clone())
        }
        Expression::Conditional {
            ty,
            cond,
            second,
            third,
        } => {
            **cond = resolve_expression(cond, ctx, table)?;
            **second = resolve_expression(second, ctx, table)?;
            **third = resolve_expression(third, ctx, table)?;

            let common_ty = second.ty().common_type(third.ty());

            **second = second.clone().cast_to(common_ty.clone());
            **third = third.clone().cast_to(common_ty.clone());

            *ty = common_ty;

            Ok(expr.clone())
        }
        Expression::FnCall {
            ty,
            ident: (ident, token),
            args,
        } => {
            let entry = table
                .get(ident)
                .expect("identifier should be in symbol table after symbol resolution");

            if let Type::Fn { params, ret } = &entry.ty {
                let args_len = args.len();

                if params.len() != args_len {
                    let tok_str = format!("{token:?}");
                    let line_content = ctx.from_src(token.location.line_span);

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
                        token.location.file_path.display(),
                        token.location.line,
                        token.location.col,
                        tok_str,
                        tok_str.len() - 1,
                        line_content,
                        "{msg}"
                    ));
                }

                for (arg_expr, param_ty) in args.iter_mut().zip(params.iter()) {
                    *arg_expr = resolve_expression(arg_expr, ctx, table)?.cast_to(param_ty.clone());
                }

                *ty = *ret.clone();

                Ok(expr.clone())
            } else {
                let tok_str = format!("{token:?}");
                let line_content = ctx.from_src(token.location.line_span);

                Err(fmt_token_err!(
                    token.location.file_path.display(),
                    token.location.line,
                    token.location.col,
                    tok_str,
                    tok_str.len() - 1,
                    line_content,
                    "called object '{tok_str}' is not a function",
                ))
            }
        }
    }
}
