//! Symbol Resolution
//!
//! Semantic analysis pass that resolves each encountered symbol to its
//! canonical representation and enforces semantic constraints.

use std::collections::HashMap;

use crate::compiler::frontend::ast::{
    AST, Block, BlockItem, Declaration, Expression, ForInit, Function, LabeledStatement, Statement,
};
use crate::compiler::frontend::parser::semantics::Scope;
use crate::{Context, Result, fmt_token_err};

/// Symbol binding within a scope.
#[derive(Debug, Clone, Hash, PartialEq, Eq)]
struct BindingKey {
    ident: String,
    scope: usize,
}

/// Semantic information associated with a symbol binding.
#[derive(Debug, Clone)]
struct BindingInfo {
    /// Canonical form of the identifier.
    canonical: String,
}

/// Helper for performing symbol resolution of symbols in an _AST_.
#[derive(Debug, Default)]
struct SymbolResolver {
    bindings: HashMap<BindingKey, BindingInfo>,
    scope: Scope,
}

impl SymbolResolver {
    /// Generates a unique temporary identifier, prepending `prefix`.
    fn new_tmp(&self, prefix: &str) -> String {
        // The `.` separator prevents collisions with user-defined identifiers.
        format!("{prefix}.{}", self.scope.current_scope())
    }

    /// Registers `ident` in its appropriate scope, returning its canonical
    /// representation.
    fn register_ident(&mut self, ident: &str) -> String {
        let resolved_ident = self.new_tmp(ident);

        self.bindings.insert(
            BindingKey {
                ident: ident.to_string(),
                scope: self.scope.current_scope(),
            },
            BindingInfo {
                canonical: resolved_ident.clone(),
            },
        );

        resolved_ident
    }

    /// Returns the binding information for `ident`, or `None` if it has not
    /// been declared.
    fn resolve_ident(&self, ident: &str) -> Option<BindingInfo> {
        let mut key = BindingKey {
            ident: ident.to_string(),
            scope: usize::MAX,
        };

        for scope in self.scope.active_scopes.iter().rev() {
            key.scope = *scope;

            if let Some(bind_info) = self.bindings.get(&key) {
                return Some(bind_info.clone());
            }
        }

        None
    }

    /// Ensures `ident` has not been declared in the current scope.
    ///
    /// # Errors
    ///
    /// Returns an error if a previous declaration exists in the current scope.
    fn check_ident_conflict(&self, ident: &str) -> std::result::Result<(), ()> {
        if self.bindings.contains_key(&BindingKey {
            ident: ident.to_string(),
            scope: self.scope.current_scope(),
        }) {
            return Err(());
        }

        Ok(())
    }
}

/// Performs semantic analysis on an _AST_, resolving symbols and validating
/// declarations/definitions within each function scope.
///
/// # Errors
///
/// Returns an error if the _AST_ contains semantic violations.
pub fn symbol_resolution<'a>(mut ast: AST<'a>, ctx: &Context<'_>) -> Result<AST<'a>> {
    let mut resolver = SymbolResolver::default();
    resolve_function(&mut ast.program, ctx, &mut resolver)?;

    Ok(ast)
}

fn resolve_function(
    f: &mut Function<'_>,
    ctx: &Context<'_>,
    resolver: &mut SymbolResolver,
) -> Result<()> {
    resolver.scope.enter_scope();

    resolve_block(&mut f.body, ctx, resolver)?;

    resolver.scope.reset_to_file_scope();

    Ok(())
}

fn resolve_block(
    block: &mut Block<'_>,
    ctx: &Context<'_>,
    resolver: &mut SymbolResolver,
) -> Result<()> {
    for item in &mut block.items {
        match item {
            BlockItem::Stmt(stmt) => resolve_statement(stmt, ctx, resolver)?,
            BlockItem::Decl(decl) => resolve_declaration(decl, ctx, resolver)?,
        }
    }

    Ok(())
}

fn resolve_statement(
    stmt: &mut Statement<'_>,
    ctx: &Context<'_>,
    resolver: &mut SymbolResolver,
) -> Result<()> {
    match stmt {
        Statement::Return(expr) | Statement::Expression(expr) => {
            resolve_expression(expr, ctx, resolver)
        }
        Statement::If {
            cond,
            then,
            opt_else,
        } => {
            resolve_expression(cond, ctx, resolver)?;
            resolve_statement(then, ctx, resolver)?;

            if let Some(stmt) = opt_else {
                resolve_statement(stmt, ctx, resolver)?;
            }

            Ok(())
        }
        Statement::Compound(block) => {
            resolver.scope.enter_scope();

            resolve_block(block, ctx, resolver)?;

            resolver.scope.exit_scope();

            Ok(())
        }
        Statement::Label(label_stmt) => {
            let stmt = match label_stmt {
                LabeledStatement::Label { stmt, .. } | LabeledStatement::Default { stmt, .. } => {
                    stmt
                }
                LabeledStatement::Case { expr, stmt, .. } => {
                    resolve_expression(expr, ctx, resolver)?;
                    stmt
                }
            };

            resolve_statement(stmt, ctx, resolver)
        }
        Statement::While { cond, stmt, .. }
        | Statement::Do { stmt, cond, .. }
        | Statement::Switch { cond, stmt, .. } => {
            resolve_expression(cond, ctx, resolver)?;
            resolve_statement(stmt, ctx, resolver)
        }
        Statement::For {
            init,
            cond,
            post,
            stmt,
            ..
        } => {
            // Only declaration initializers introduce a new scope.
            let enter_scope = matches!(&**init, ForInit::Decl(_));
            if enter_scope {
                resolver.scope.enter_scope();
            }

            match &mut **init {
                ForInit::Decl(decl) => {
                    resolve_declaration(decl, ctx, resolver)?;
                }
                ForInit::Expr(init) => {
                    if let Some(init) = init {
                        resolve_expression(init, ctx, resolver)?;
                    }
                }
            }

            if let Some(cond) = cond {
                resolve_expression(cond, ctx, resolver)?;
            }

            if let Some(post) = post {
                resolve_expression(post, ctx, resolver)?;
            }

            resolve_statement(stmt, ctx, resolver)?;

            if enter_scope {
                resolver.scope.exit_scope();
            }

            Ok(())
        }
        Statement::Goto { .. }
        | Statement::Break { .. }
        | Statement::Continue { .. }
        | Statement::Empty => Ok(()),
    }
}

fn resolve_declaration(
    decl: &mut Declaration<'_>,
    ctx: &Context<'_>,
    resolver: &mut SymbolResolver,
) -> Result<()> {
    let Declaration {
        ident: (ident, token),
        init,
        ..
    } = decl;

    if resolver.check_ident_conflict(ident).is_err() {
        let tok_str = format!("{token:?}");
        let line_content = ctx.from_src(token.loc.line_span);

        let msg = format!("redefinition of '{tok_str}'");

        return Err(fmt_token_err!(
            token.loc.file_path.display(),
            token.loc.line,
            token.loc.col,
            tok_str,
            tok_str.len() - 1,
            line_content,
            "{msg}",
        ));
    }

    *ident = resolver.register_ident(ident);

    if let Some(init) = init {
        resolve_expression(init, ctx, resolver)?;
    }

    Ok(())
}

fn resolve_expression(
    expr: &mut Expression<'_>,
    ctx: &Context<'_>,
    resolver: &mut SymbolResolver,
) -> Result<()> {
    match expr {
        Expression::Var {
            ident: (ident, token),
        } => {
            if let Some(bind_info) = resolver.resolve_ident(ident) {
                *ident = bind_info.canonical;
            } else {
                let tok_str = format!("{token:?}");
                let line_content = ctx.from_src(token.loc.line_span);

                return Err(fmt_token_err!(
                    token.loc.file_path.display(),
                    token.loc.line,
                    token.loc.col,
                    tok_str,
                    tok_str.len() - 1,
                    line_content,
                    "'{tok_str}' undeclared"
                ));
            }

            Ok(())
        }
        Expression::Unary { expr, .. } => resolve_expression(expr, ctx, resolver),
        Expression::Binary { lhs, rhs, .. } => {
            resolve_expression(lhs, ctx, resolver)?;
            resolve_expression(rhs, ctx, resolver)
        }
        Expression::Assignment {
            lvalue,
            rvalue,
            token,
        } => {
            if let Expression::Var { .. } = **lvalue {
                resolve_expression(lvalue, ctx, resolver)?;
                resolve_expression(rvalue, ctx, resolver)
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
                    "lvalue required as left operand of assignment"
                ))
            }
        }
        Expression::Conditional {
            cond,
            second,
            third,
        } => {
            resolve_expression(cond, ctx, resolver)?;
            resolve_expression(second, ctx, resolver)?;
            resolve_expression(third, ctx, resolver)
        }
        Expression::Constant(_) => Ok(()),
    }
}
