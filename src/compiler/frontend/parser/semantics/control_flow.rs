//! Control-Flow Analysis
//!
//! Semantic analysis pass that resolves labels for escapable control-flow
//! constructs and validates the usage of `break`/`continue` statements within
//! each function scope.

use crate::compiler::frontend::ast::{
    AST, Block, BlockItem, Declaration, LabeledStatement, Statement,
};
use crate::{Context, Result, fmt_token_err};

/// Type of escapable control-flow construct.
#[derive(Debug, Clone, Copy)]
enum CtrlType {
    Loop,
    Switch,
}

/// Identifies an escapable control-flow construct.
#[derive(Debug, Clone, Copy)]
struct CtrlLabel<'a> {
    label: &'a str,
    ty: CtrlType,
}

/// Helper for performing control-flow analysis in an _AST_.
#[derive(Debug, Default)]
struct CtrlResolver<'a> {
    labels: Vec<CtrlLabel<'a>>,
    loop_count: usize,
    switch_count: usize,
}

impl<'a> CtrlResolver<'a> {
    /// Generates a unique label identifier with the given `CtrlType`.
    fn new_label(&mut self, ty: CtrlType) -> String {
        // The `.` separator prevents collisions with user-defined labels.
        match ty {
            CtrlType::Loop => {
                let label = format!("loop.{}", self.loop_count);
                self.loop_count += 1;

                label
            }
            CtrlType::Switch => {
                let label = format!("switch.{}", self.switch_count);
                self.switch_count += 1;

                label
            }
        }
    }

    /// Enters a control-flow context with the given `label` and `ty`.
    fn enter_ctrl(&mut self, label: &'a str, ty: CtrlType) {
        self.labels.push(CtrlLabel { label, ty });
    }

    /// Exits the most recent control-flow context.
    fn exit_ctrl(&mut self) {
        self.labels.pop();
    }

    /// Returns a reference to the current control-flow context, or `None` if no
    /// context is available.
    fn current_ctrl(&self) -> Option<&'a CtrlLabel<'_>> {
        self.labels.last()
    }

    /// Returns a reference to the nearest enclosing loop, or `None` if no loop
    /// context is active.
    fn current_loop(&self) -> Option<&'a CtrlLabel<'_>> {
        self.labels
            .iter()
            .rev()
            .find(|ctrl| matches!(ctrl.ty, CtrlType::Loop))
    }
}

/// Performs semantic analysis on an _AST_, resolving labels for escapable
/// control-flow constructs and validating the usage of `break`/`continue`
/// statements within each function scope.
///
/// # Errors
///
/// Returns an error if the _AST_ contains semantic violations.
pub fn ctrl_resolution<'a>(mut ast: AST<'a>, ctx: &Context<'_>) -> Result<AST<'a>> {
    let mut resolver = CtrlResolver::default();

    for decl in &mut ast.program {
        if let Declaration::Fn(f) = decl
            && let Some(body) = &mut f.body
        {
            resolve_block(body, ctx, &mut resolver)?;
        }
    }

    Ok(ast)
}

fn resolve_block<'a>(
    block: &'a mut Block<'_>,
    ctx: &Context<'_>,
    resolver: &mut CtrlResolver<'a>,
) -> Result<()> {
    for item in &mut block.items {
        if let BlockItem::Stmt(stmt) = item {
            resolve_statement(stmt, ctx, resolver)?;
        }
    }

    Ok(())
}

fn resolve_statement<'a>(
    stmt: &'a mut Statement<'_>,
    ctx: &Context<'_>,
    resolver: &mut CtrlResolver<'a>,
) -> Result<()> {
    match stmt {
        Statement::If { then, opt_else, .. } => {
            resolve_statement(then, ctx, resolver)?;

            if let Some(else_stmt) = opt_else {
                resolve_statement(else_stmt, ctx, resolver)?;
            }
        }
        Statement::Compound(block) => {
            resolve_block(block, ctx, resolver)?;
        }
        Statement::Label(label_stmt) => {
            let stmt = match label_stmt {
                LabeledStatement::Label { stmt, .. }
                | LabeledStatement::Case { stmt, .. }
                | LabeledStatement::Default { stmt, .. } => stmt,
            };

            resolve_statement(stmt, ctx, resolver)?;
        }
        Statement::Break { label, token } => {
            if let Some(ctrl) = resolver.current_ctrl() {
                *label = ctrl.label.to_string();
            } else {
                let tok_str = format!("{token:?}");
                let line_content = ctx.from_src(token.location.line_span);

                return Err(fmt_token_err!(
                    token.location.file_path.display(),
                    token.location.line,
                    token.location.col,
                    tok_str,
                    tok_str.len() - 1,
                    line_content,
                    "break statement not within a loop or switch"
                ));
            }
        }
        Statement::Continue { label, token } => {
            if let Some(ctrl) = resolver.current_loop() {
                *label = ctrl.label.to_string();
            } else {
                let tok_str = format!("{token:?}");
                let line_content = ctx.from_src(token.location.line_span);

                return Err(fmt_token_err!(
                    token.location.file_path.display(),
                    token.location.line,
                    token.location.col,
                    tok_str,
                    tok_str.len() - 1,
                    line_content,
                    "continue statement not within a loop"
                ));
            }
        }
        Statement::While { stmt, label, .. }
        | Statement::Do { stmt, label, .. }
        | Statement::For { stmt, label, .. } => {
            *label = resolver.new_label(CtrlType::Loop);

            resolver.enter_ctrl(label, CtrlType::Loop);

            resolve_statement(stmt, ctx, resolver)?;

            resolver.exit_ctrl();
        }
        Statement::Switch {
            stmt, switch_label, ..
        } => {
            *switch_label = resolver.new_label(CtrlType::Switch);

            resolver.enter_ctrl(switch_label, CtrlType::Switch);

            resolve_statement(stmt, ctx, resolver)?;

            resolver.exit_ctrl();
        }
        Statement::Return(_)
        | Statement::Expression(_)
        | Statement::Goto { .. }
        | Statement::Empty => {}
    }

    Ok(())
}
