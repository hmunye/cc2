//! Label Analysis
//!
//! Semantic analysis pass that validates label declarations and `goto`
//! statements within each function scope.

use std::collections::HashMap;
use std::collections::hash_map::Entry;

use crate::compiler::frontend::ast::{AST, BlockItem, Statement};
use crate::compiler::frontend::lexer::Token;
use crate::{Context, Result, fmt_token_err};

/// Helper for performing label analysis in an _AST_.
#[derive(Debug, Default)]
struct LabelResolver<'a> {
    labels: HashMap<String, String>,
    pending_gotos: Vec<(String, Token<'a>)>,
    fn_ident: &'a str,
}

impl<'a> LabelResolver<'a> {
    /// Generates a unique label identifier, appending `suffix`.
    fn new_label(&self, suffix: &str) -> String {
        // The `.` separator prevents collisions with user-defined labels.
        format!("{}.{suffix}", self.fn_ident)
    }

    /// Records a `goto` target and its associated token in the current function
    /// scope.
    fn register_goto(&mut self, pair: (&str, &Token<'a>)) {
        self.pending_gotos.push((pair.0.to_string(), *pair.1));
    }

    /// Validates all recorded `goto` statements against the labels declared
    /// within the current function scope, clearing the pending statements.
    ///
    /// # Errors
    ///
    /// Returns an error if any `goto` statement references an undefined label
    /// within the current function scope.
    fn validate_gotos(&mut self) -> core::result::Result<(), (String, Token<'_>)> {
        for (label, token) in self.pending_gotos.drain(..) {
            if !self.labels.contains_key(&label) {
                return Err((label, token));
            }
        }

        Ok(())
    }

    /// Returns `true` if the label is already registered in the current
    /// function scope, registering it otherwise.
    fn is_label_registered(&mut self, label: &str) -> bool {
        let canonical = self.new_label(label);

        match self.labels.entry(label.to_string()) {
            Entry::Occupied(_) => true,
            Entry::Vacant(entry) => {
                entry.insert(canonical);
                false
            }
        }
    }
}

/// Performs semantic analysis on an _AST_, analyzing labels and validating
/// `goto` targets within each function scope.
///
/// # Errors
///
/// Returns an error if the _AST_ contains semantic violations.
pub fn label_resolution(ast: &mut AST<'_>, ctx: &Context<'_>) -> Result<()> {
    fn resolve_statement<'a>(
        stmt: &Statement<'a>,
        ctx: &Context<'_>,
        resolver: &mut LabelResolver<'a>,
    ) -> Result<()> {
        match stmt {
            Statement::If { then, opt_else, .. } => {
                resolve_statement(then, ctx, resolver)?;

                if let Some(stmt) = opt_else {
                    resolve_statement(stmt, ctx, resolver)?;
                }
            }
            Statement::Goto { target, token } => resolver.register_goto((target, token)),
            Statement::Labeled { label, token, stmt } => {
                if resolver.is_label_registered(label) {
                    let tok_str = format!("{token:?}");
                    let line_content = ctx.from_src(token.loc.line_span);

                    return Err(fmt_token_err!(
                        token.loc.file_path.display(),
                        token.loc.line,
                        token.loc.col,
                        tok_str,
                        tok_str.len() - 1,
                        line_content,
                        "duplicate label '{tok_str}'",
                    ));
                }

                resolve_statement(stmt, ctx, resolver)?;
            }
            Statement::Return(_) | Statement::Expression(_) | Statement::Empty => {}
        }

        Ok(())
    }

    let mut resolver = LabelResolver::default();

    let f = &mut ast.program;
    resolver.fn_ident = &f.ident.0;

    for item in &f.body {
        if let BlockItem::Stmt(stmt) = item {
            resolve_statement(stmt, ctx, &mut resolver)?;
        }
    }

    if let Err((label, token)) = resolver.validate_gotos() {
        let tok_str = format!("{token:?}");
        let line_content = ctx.from_src(token.loc.line_span);

        return Err(fmt_token_err!(
            token.loc.file_path.display(),
            token.loc.line,
            token.loc.col,
            tok_str,
            tok_str.len() - 1,
            line_content,
            "label '{label}' used but not defined",
        ));
    }

    for item in &mut f.body {
        if let BlockItem::Stmt(stmt) = item {
            label_update(stmt, &resolver);
        }
    }

    Ok(())
}

/// Replaces a label declaration or `goto` target in the _AST_ statement with
/// it's canonical identifier.
fn label_update(stmt: &mut Statement<'_>, resolver: &LabelResolver<'_>) {
    match stmt {
        Statement::If { then, opt_else, .. } => {
            label_update(then, resolver);

            if let Some(stmt) = opt_else {
                label_update(stmt, resolver);
            }
        }
        Statement::Goto { target, .. } => {
            target.clone_from(
                resolver
                    .labels
                    .get(target)
                    .expect("`goto` target should have been encountered during label resolution"),
            );
        }
        Statement::Labeled { label, stmt, .. } => {
            label.clone_from(
                resolver
                    .labels
                    .get(label)
                    .expect("label should have been encountered during label resolution"),
            );

            label_update(stmt, resolver);
        }
        Statement::Return(_) | Statement::Expression(_) | Statement::Empty => {}
    }
}
