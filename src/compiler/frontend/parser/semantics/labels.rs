//! Label Analysis
//!
//! Semantic analysis pass that validates label declarations and `goto`
//! statements within each function scope.

use std::collections::HashMap;
use std::collections::hash_map::Entry;

use crate::compiler::frontend::ast::{
    AST, Block, BlockItem, Declaration, LabeledStatement, Statement,
};
use crate::compiler::frontend::lexer::Token;
use crate::{Context, Result, fmt_token_err};

/// Helper for performing label analysis in an _AST_.
#[derive(Debug, Default)]
struct LabelResolver<'a> {
    labels: HashMap<String, String>,
    pending_gotos: Vec<(String, Token<'a>)>,
    fn_ident: String,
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

    fn reset(&mut self, ident: &str) {
        self.labels.clear();
        self.fn_ident = ident.to_string();
    }
}

/// Performs semantic analysis on an _AST_, analyzing labels and validating
/// `goto` targets within each function scope.
///
/// # Errors
///
/// Returns an error if the _AST_ contains semantic violations.
pub fn label_resolution<'a>(mut ast: AST<'a>, ctx: &Context<'_>) -> Result<AST<'a>> {
    fn resolve_block<'a>(
        block: &Block<'a>,
        ctx: &Context<'_>,
        resolver: &mut LabelResolver<'a>,
    ) -> Result<()> {
        for item in &block.items {
            if let BlockItem::Stmt(stmt) = item {
                resolve_statement(stmt, ctx, resolver)?;
            }
        }

        Ok(())
    }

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
            Statement::Compound(block) => resolve_block(block, ctx, resolver)?,
            Statement::Label(label_stmt) => match label_stmt {
                LabeledStatement::Label { label, stmt, token } => {
                    if resolver.is_label_registered(label) {
                        let tok_str = format!("{token:?}");
                        let line_content = ctx.from_src(token.location.line_span);

                        return Err(fmt_token_err!(
                            token.location.file_path.display(),
                            token.location.line,
                            token.location.col,
                            tok_str,
                            tok_str.len() - 1,
                            line_content,
                            "duplicate label '{tok_str}'",
                        ));
                    }

                    resolve_statement(stmt, ctx, resolver)?;
                }
                LabeledStatement::Case { stmt, .. } | LabeledStatement::Default { stmt, .. } => {
                    resolve_statement(stmt, ctx, resolver)?;
                }
            },
            Statement::Goto { target, token } => resolver.register_goto((target, token)),
            Statement::While { stmt, .. }
            | Statement::Do { stmt, .. }
            | Statement::For { stmt, .. }
            | Statement::Switch { stmt, .. } => {
                resolve_statement(stmt, ctx, resolver)?;
            }
            Statement::Return(_)
            | Statement::Expression(_)
            | Statement::Break { .. }
            | Statement::Continue { .. }
            | Statement::Empty => {}
        }

        Ok(())
    }

    // Labels live in a different namespace from ordinary identifiers within the
    // same function scope.
    let mut resolver = LabelResolver::default();

    for decl in &mut ast.program {
        if let Declaration::Fn(f) = decl
            && let Some(body) = &mut f.body
        {
            resolver.reset(&f.ident.0);

            resolve_block(body, ctx, &mut resolver)?;

            if let Err((label, token)) = resolver.validate_gotos() {
                let tok_str = format!("{token:?}");
                let line_content = ctx.from_src(token.location.line_span);

                return Err(fmt_token_err!(
                    token.location.file_path.display(),
                    token.location.line,
                    token.location.col,
                    tok_str,
                    tok_str.len() - 1,
                    line_content,
                    "label '{label}' used but not defined",
                ));
            }

            update_labels(body, &resolver);
        }
    }

    Ok(ast)
}

/// Replaces a label declaration or `goto` target in the _AST_ statement with
/// it's canonical identifier.
fn update_labels<'a>(body: &mut Block<'a>, resolver: &LabelResolver<'a>) {
    fn resolve_block<'a>(block: &mut Block<'a>, resolver: &LabelResolver<'a>) {
        for item in &mut block.items {
            if let BlockItem::Stmt(stmt) = item {
                resolve_statement(stmt, resolver);
            }
        }
    }

    fn resolve_statement<'a>(stmt: &mut Statement<'a>, resolver: &LabelResolver<'a>) {
        match stmt {
            Statement::If { then, opt_else, .. } => {
                resolve_statement(then, resolver);

                if let Some(stmt) = opt_else {
                    resolve_statement(stmt, resolver);
                }
            }
            Statement::Compound(block) => resolve_block(block, resolver),
            Statement::Label(label_stmt) => match label_stmt {
                LabeledStatement::Label { label, stmt, .. } => {
                    label.clone_from(
                        resolver
                            .labels
                            .get(label)
                            .expect("label should have been encountered during label resolution"),
                    );

                    resolve_statement(stmt, resolver);
                }
                LabeledStatement::Case { stmt, .. } | LabeledStatement::Default { stmt, .. } => {
                    resolve_statement(stmt, resolver);
                }
            },
            Statement::Goto { target, .. } => {
                target.clone_from(
                    resolver.labels.get(target).expect(
                        "`goto` target should have been encountered during label resolution",
                    ),
                );
            }
            Statement::While { stmt, .. }
            | Statement::Do { stmt, .. }
            | Statement::For { stmt, .. }
            | Statement::Switch { stmt, .. } => {
                resolve_statement(stmt, resolver);
            }
            Statement::Return(_)
            | Statement::Expression(_)
            | Statement::Break { .. }
            | Statement::Continue { .. }
            | Statement::Empty => {}
        }
    }

    resolve_block(body, resolver);
}
