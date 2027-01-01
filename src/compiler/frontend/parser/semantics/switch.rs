//! Switch Analysis
//!
//! Semantic analysis pass which resolves `switch` statements and their
//! `case`/`default` labels.

use std::collections::{HashMap, HashSet};
use std::ffi::{c_int, c_long, c_uint, c_ulong};

use crate::compiler::frontend::ast::{
    AST, Block, BlockItem, Declaration, Expression, LabeledStatement, Statement, SwitchCase,
};
use crate::compiler::frontend::types::{ConstantValue, Type};
use crate::{Context, Result, fmt_token_err};

/// Type of label within a `switch` statement.
#[derive(Debug, Clone, Copy)]
enum LabelType {
    Case,
    Default,
}

type ScopedSwitches<'a> =
    HashMap<String, (HashSet<ConstantValue>, Option<String>, Vec<SwitchCase<'a>>)>;

/// Helper for performing switch analysis in an _AST_.
#[derive(Debug, Default)]
struct SwitchResolver<'a> {
    labels: Vec<(String, Type)>,
    scope_cases: ScopedSwitches<'a>,
    case_count: usize,
    default_count: usize,
}

impl<'a> SwitchResolver<'a> {
    /// Generates a unique label identifier with the given `LabelType`.
    fn new_label(&mut self, kind: LabelType) -> String {
        // The `.` separator prevents collisions with user-defined labels.
        match kind {
            LabelType::Case => {
                let label = format!("case.{}", self.case_count);
                self.case_count += 1;

                label
            }
            LabelType::Default => {
                let label = format!("default.{}", self.default_count);
                self.default_count += 1;

                label
            }
        }
    }

    /// Registers a `case` expression, returning its label if its expression has
    /// not been used within the current `switch` context.
    fn register_case(
        &mut self,
        label: &str,
        ty: &Type,
        expr: &mut Expression<'a>,
    ) -> Option<String> {
        let val = match expr {
            Expression::Constant(v) => {
                *v = match ty {
                    Type::Int => ConstantValue::Int(match v {
                        ConstantValue::Int(i) => *i,
                        ConstantValue::Long(i) => *i as c_int,
                        ConstantValue::UInt(i) => i.cast_signed(),
                        ConstantValue::ULong(i) => *i as c_int,
                        ConstantValue::Double(i) => *i as c_int,
                    }),
                    Type::Long => ConstantValue::Long(match v {
                        ConstantValue::Int(i) => c_long::from(*i),
                        ConstantValue::Long(i) => *i,
                        ConstantValue::UInt(i) => c_long::from(*i),
                        ConstantValue::ULong(i) => i.cast_signed(),
                        ConstantValue::Double(i) => *i as c_long,
                    }),
                    Type::UInt => ConstantValue::UInt(match v {
                        ConstantValue::Int(i) => i.cast_unsigned(),
                        ConstantValue::Long(i) => *i as c_uint,
                        ConstantValue::UInt(i) => *i,
                        ConstantValue::ULong(i) => *i as c_uint,
                        ConstantValue::Double(i) => *i as c_uint,
                    }),
                    Type::ULong => ConstantValue::ULong(match v {
                        ConstantValue::Int(i) => *i as c_ulong,
                        ConstantValue::Long(i) => i.cast_unsigned(),
                        ConstantValue::UInt(i) => c_ulong::from(*i),
                        ConstantValue::ULong(i) => *i,
                        ConstantValue::Double(i) => *i as c_ulong,
                    }),
                    Type::Double | Type::Fn { .. } => {
                        unreachable!("switch expression must have an integer type")
                    }
                };

                *v
            }
            _ => panic!("case expressions must be constant expressions"),
        };

        let case_label = self.new_label(LabelType::Case);

        let entry = self
            .scope_cases
            .entry(label.to_string())
            .or_insert_with(|| (HashSet::new(), None, Vec::new()));

        entry.2.push(SwitchCase {
            label: case_label.clone(),
            expr: expr.clone(),
        });

        entry.0.insert(val).then_some(case_label)
    }

    /// Registers a `default` statement, returning its label if no other
    /// `default` statement has been encountered within the current `switch`.
    fn register_default(&mut self, label: &str) -> Option<String> {
        let default_label = self.new_label(LabelType::Default);

        let entry = self
            .scope_cases
            .entry(label.to_string())
            .or_insert_with(|| (HashSet::new(), None, Vec::new()));

        entry.1.is_none().then(|| {
            entry.1 = Some(default_label.clone());
            default_label
        })
    }

    /// Enters a new `switch` context with the given `label` and type of the
    /// controlling expression.
    fn enter_switch(&mut self, label: &str, ty: Type) {
        self.labels.push((label.to_string(), ty));
    }

    /// Exits the most recent `switch` context, appending the collected switch
    /// cases to `cases`.
    fn exit_switch(&mut self, cases: &mut Vec<SwitchCase<'a>>) {
        let (label, _) = self.labels.pop().expect("switch context should be active");

        let entry = self
            .scope_cases
            .entry(label)
            .or_insert_with(|| (HashSet::new(), None, Vec::new()));

        cases.append(&mut entry.2);
    }

    /// Returns the label of the current `switch` context, or `None` if no
    /// context is available.
    fn current_switch(&self) -> Option<(String, Type)> {
        self.labels.last().cloned()
    }

    /// Returns the `default` statement label if one has been encountered within
    /// the current `switch` context.
    fn current_default(&mut self) -> Option<String> {
        let label = self.current_switch()?;
        let entry = self.scope_cases.get_mut(&label.0)?;

        entry.1.take()
    }

    fn reset(&mut self) {
        self.scope_cases.clear();
        self.labels.clear();
    }
}

/// Performs semantic analysis on an _AST_, resolving `switch` statements and
/// their `case`/`default` labels.
///
/// # Errors
///
/// Returns an error if the _AST_ contains semantic violations.
pub fn switch_resolution<'a>(mut ast: AST<'a>, ctx: &Context<'_>) -> Result<AST<'a>> {
    let mut resolver = SwitchResolver::default();

    for decl in &mut ast.program {
        if let Declaration::Fn(f) = decl
            && let Some(body) = &mut f.body
        {
            resolve_block(body, ctx, &mut resolver)?;
            resolver.reset();
        }
    }

    Ok(ast)
}

fn resolve_block<'a>(
    block: &mut Block<'a>,
    ctx: &Context<'_>,
    resolver: &mut SwitchResolver<'a>,
) -> Result<()> {
    for item in &mut block.items {
        if let BlockItem::Stmt(stmt) = item {
            resolve_statement(stmt, ctx, resolver)?;
        }
    }

    Ok(())
}

fn resolve_statement<'a>(
    stmt: &mut Statement<'a>,
    ctx: &Context<'_>,
    resolver: &mut SwitchResolver<'a>,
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
        Statement::Label(label_stmt) => match label_stmt {
            LabeledStatement::Label { stmt, .. } => {
                resolve_statement(stmt, ctx, resolver)?;
            }
            LabeledStatement::Case {
                label,
                expr,
                stmt,
                token,
            } => {
                if let Some((ctx_label, ctx_type)) = resolver.current_switch() {
                    if Type::Double == expr.ty() {
                        let tok_str = format!("{token:?}");
                        let line_content = ctx.from_src(token.location.line_span);

                        return Err(fmt_token_err!(
                            token.location.file_path.display(),
                            token.location.line,
                            token.location.col,
                            tok_str,
                            tok_str.len() - 1,
                            line_content,
                            "case label does not reduce to an integer constant",
                        ));
                    }

                    if let Some(case_label) =
                        resolver.register_case(ctx_label.as_str(), &ctx_type, expr)
                    {
                        *label = case_label;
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
                            "duplicate case value"
                        ));
                    }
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
                        "case label not within a switch statement"
                    ));
                }

                resolve_statement(stmt, ctx, resolver)?;
            }
            LabeledStatement::Default { label, stmt, token } => {
                if let Some(ctx_label) = resolver.current_switch() {
                    if let Some(default_label) = resolver.register_default(ctx_label.0.as_str()) {
                        *label = default_label;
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
                            "multiple default labels in one switch statement"
                        ));
                    }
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
                        "default label not within a switch statement"
                    ));
                }

                resolve_statement(stmt, ctx, resolver)?;
            }
        },
        Statement::While { stmt, .. }
        | Statement::Do { stmt, .. }
        | Statement::For { stmt, .. } => {
            resolve_statement(stmt, ctx, resolver)?;
        }
        Statement::Switch {
            cond,
            stmt,
            cases,
            default_label,
            switch_label,
            token,
        } => {
            let cond_ty = cond.ty();

            if Type::Double == cond_ty {
                let tok_str = format!("{token:?}");
                let line_content = ctx.from_src(token.location.line_span);

                return Err(fmt_token_err!(
                    token.location.file_path.display(),
                    token.location.line,
                    token.location.col,
                    tok_str,
                    tok_str.len() - 1,
                    line_content,
                    "switch quantity not an integer",
                ));
            }

            resolver.enter_switch(switch_label, cond_ty);

            resolve_statement(stmt, ctx, resolver)?;

            *default_label = resolver.current_default();

            resolver.exit_switch(cases);
        }
        Statement::Return(_)
        | Statement::Expression(_)
        | Statement::Break { .. }
        | Statement::Continue { .. }
        | Statement::Goto { .. }
        | Statement::Empty => {}
    }

    Ok(())
}
