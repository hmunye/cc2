//! Symbol Resolution
//!
//! Semantic analysis pass that resolves each encountered symbol to its
//! canonical representation and enforces semantic constraints.

use std::collections::HashMap;

use crate::compiler::frontend::ast::{
    AST, Block, BlockItem, Declaration, Expression, ForInit, Function, LabeledStatement, Param,
    Statement, StorageClass,
};
use crate::compiler::frontend::parser::SymbolTable;
use crate::compiler::frontend::parser::semantics::{
    Linkage, Scope, StaticInit, StorageDuration, SymbolState, convert_bindings_map,
};
use crate::compiler::frontend::types::Type;
use crate::{Context, Result, fmt_token_err};

/// Symbol binding within a scope.
#[derive(Debug, Clone, Hash, PartialEq, Eq)]
pub struct BindingKey {
    pub ident: String,
    pub scope: usize,
}

/// Semantic information associated with a symbol binding.
#[derive(Debug, Clone)]
pub struct BindingInfo {
    /// Canonical form of the identifier.
    pub canonical: String,
    pub state: SymbolState,
    pub linkage: Option<Linkage>,
    pub duration: Option<StorageDuration>,
    pub ty: Type,
    /// Proxy entries are introduced for block-scope `extern` declarations so
    /// that the symbol can be resolved from file-scope. They do not represent
    /// actual declarations in the source code.
    pub is_proxy: bool,
}

/// Conflict between declarations or definitions of a symbol.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConflictStatus {
    /// Variable has already been declared or defined.
    Var,
    /// Declaration has conflicting linkage with a previous declaration. Stores
    /// the linkage of the previous declaration.
    Linkage(Option<Linkage>),
    /// Function has already been defined.
    Fn,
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

    /// Ensures `ident` has not been declared in the current scope.
    ///
    /// # Errors
    ///
    /// Returns an error if a previous declaration exists in the current scope.
    fn check_ident_conflict(
        &self,
        ident: &str,
        state: SymbolState,
        mut linkage: Option<Linkage>,
        storage: Option<StorageClass>,
        ty: &Type,
    ) -> std::result::Result<Option<Linkage>, ConflictStatus> {
        let mut key = BindingKey {
            ident: ident.to_string(),
            scope: self.scope.current_scope(),
        };

        if let Some(info) = self.bindings.get(&key) {
            // Declaration cannot change a symbol's linkage from one kind to
            // another.
            if linkage.is_some() != info.linkage.is_some() {
                return Err(ConflictStatus::Linkage(info.linkage));
            }

            if info.linkage.is_some()
                && (matches!(
                    (ty, storage),
                    (Type::Fn { .. }, Some(StorageClass::Extern) | None)
                ) || (matches!(ty, Type::Int) && storage == Some(StorageClass::Extern)))
            {
                // Inherit the linkage of the previous visible declaration.
                linkage = info.linkage;
            }

            if matches!(
                (linkage, info.linkage),
                (Some(Linkage::External), Some(Linkage::Internal))
                    | (Some(Linkage::Internal), Some(Linkage::External))
            ) {
                return Err(ConflictStatus::Linkage(info.linkage));
            }

            match (ty, info.ty.clone()) {
                (Type::Fn { .. }, Type::Fn { .. }) => {
                    // Multiple function declarations always allowed, not
                    // definitions.
                    if matches!(
                        (state, info.state),
                        (SymbolState::Defined, SymbolState::Defined)
                    ) {
                        return Err(ConflictStatus::Fn);
                    }
                }
                (Type::Int, Type::Int) => {
                    match (linkage, state, info.state) {
                        // Multiple tentative declarations are allowed with
                        // internal linkage, as are declarations without a 
                        // definition.
                        (
                            Some(Linkage::Internal),
                            SymbolState::Tentative | SymbolState::Declared,
                            _,
                        ) |
                        // Previous tentative declaration or declaration
                        // without a definition does not prevent redeclaration.
                        (_, _, SymbolState::Tentative | SymbolState::Declared) => {}
                        _ => return Err(ConflictStatus::Var),
                    }
                }
                _ => {}
            }
        } else if linkage.is_some() {
            key.scope = Scope::FILE_SCOPE;

            if let Some(info) = self.bindings.get(&key) {
                // Inherit the linkage of the previous visible declaration.
                linkage = info.linkage;
            }
        }

        Ok(linkage)
    }

    /// Registers `ident` in its appropriate scope, returning its canonical
    /// representation.
    fn register_ident(
        &mut self,
        ident: &str,
        state: SymbolState,
        linkage: Option<Linkage>,
        duration: Option<StorageDuration>,
        ty: &Type,
    ) -> String {
        let resolved_ident = if linkage.is_some() {
            ident.to_string()
        } else {
            self.new_tmp(ident)
        };

        let mut insert_binding = |scope, is_proxy| {
            let key = BindingKey {
                ident: ident.to_string(),
                scope,
            };

            self.bindings
                .entry(key)
                .and_modify(|binding| {
                    // Promote proxy entries to actual declarations and update
                    // the state without allowing declarations to overwrite
                    // existing definitions.
                    if binding.state.is_promotable(state) {
                        binding.is_proxy = false;
                        binding.state = state;
                    }

                    // Only file-scope `extern` declarations establish external
                    // linkage; block-scope declarations inherit the linkage
                    // of an existing visible declaration.
                    if linkage == Some(Linkage::External) && self.scope.is_at_file_scope() {
                        binding.linkage = linkage;
                    }
                })
                .or_insert_with(|| BindingInfo {
                    canonical: resolved_ident.clone(),
                    state,
                    linkage,
                    duration,
                    ty: ty.clone(),
                    is_proxy,
                });
        };

        insert_binding(self.scope.current_scope(), false);

        // Add a file-scope proxy for block-scope declarations with external
        // linkage.
        if !self.scope.is_at_file_scope() && linkage == Some(Linkage::External) {
            insert_binding(Scope::FILE_SCOPE, true);
        }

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

            if let Some(bind_info) = self.bindings.get(&key)
                // Ignore any proxy entries.
                && !bind_info.is_proxy
            {
                return Some(bind_info.clone());
            }
        }

        None
    }
}

/// Performs semantic analysis on an _AST_, resolving symbols and validating
/// declarations/definitions within each function scope.
///
/// # Errors
///
/// Returns an error if the _AST_ contains semantic violations.
pub fn symbol_resolution<'a>(
    mut ast: AST<'a>,
    ctx: &Context<'_>,
) -> Result<(AST<'a>, SymbolTable)> {
    let mut resolver = SymbolResolver::default();

    for decl in &mut ast.program {
        resolve_declaration(decl, ctx, &mut resolver)?;
    }

    Ok((ast, convert_bindings_map(resolver.bindings)))
}

fn resolve_declaration(
    decl: &mut Declaration<'_>,
    ctx: &Context<'_>,
    resolver: &mut SymbolResolver,
) -> Result<()> {
    match decl {
        var @ Declaration::Var { .. } => resolve_variable(var, ctx, resolver),
        Declaration::Fn(f) => resolve_function(f, ctx, resolver),
    }
}

fn resolve_variable(
    var: &mut Declaration<'_>,
    ctx: &Context<'_>,
    resolver: &mut SymbolResolver,
) -> Result<()> {
    if let Declaration::Var {
        specs,
        ident: (ident, token),
        init,
    } = var
    {
        let mut linkage = match specs.storage {
            Some(StorageClass::Extern) => Some(Linkage::External),
            Some(StorageClass::Static) => {
                if resolver.scope.is_at_file_scope() {
                    Some(Linkage::Internal)
                } else {
                    None
                }
            }
            None if resolver.scope.is_at_file_scope() => Some(Linkage::External),
            _ => None,
        };

        let duration = if resolver.scope.is_at_file_scope() || specs.storage.is_some() {
            Some(StorageDuration::Static)
        } else {
            Some(StorageDuration::Automatic)
        };

        let state = if duration == Some(StorageDuration::Static) {
            if let Some(init) = init {
                if let Expression::Constant(v) = init {
                    SymbolState::Initialized(StaticInit::from(*v))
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
                        "initializer element is not constant",
                    ));
                }
            } else if specs.storage == Some(StorageClass::Extern) {
                SymbolState::Declared
            } else if resolver.scope.is_at_file_scope() {
                SymbolState::Tentative
            } else {
                SymbolState::Defined
            }
        } else {
            SymbolState::Defined
        };

        linkage = match resolver.check_ident_conflict(
            ident,
            state,
            linkage,
            specs.storage,
            &specs.ty,
        ) {
            Ok(linkage) => linkage,
            Err(status) => {
                let tok_str = format!("{token:?}");
                let line_content = ctx.from_src(token.location.line_span);

                let msg = match status {
                    ConflictStatus::Var => {
                        format!("redefinition of '{tok_str}'")
                    }
                    ConflictStatus::Linkage(prev_linkage) => match specs.storage {
                        Some(StorageClass::Static) => {
                            let prev_msg = match prev_linkage {
                                Some(Linkage::External) => "extern declaration",
                                None => "declaration with no linkage",
                                Some(Linkage::Internal) => unreachable!(
                                    "internal linkage conflict cannot occur when previous linkage is the same"
                                ),
                            };

                            format!("static declaration of '{tok_str}' follows {prev_msg}")
                        }
                        Some(StorageClass::Extern) => {
                            let prev_msg = match prev_linkage {
                                Some(Linkage::Internal) => "static declaration",
                                None => "declaration with no linkage",
                                Some(Linkage::External) => unreachable!(
                                    "external linkage conflict cannot occur when previous linkage is the same"
                                ),
                            };

                            format!("extern declaration of '{tok_str}' follows {prev_msg}")
                        }
                        None => {
                            debug_assert!(
                                prev_linkage.is_some(),
                                "no linkage conflict should not occur since they do not differ"
                            );
                            debug_assert!(
                                prev_linkage != Some(Linkage::Internal),
                                "internal linkage conflict should not occur with a variable in the current scope"
                            );

                            match prev_linkage {
                                Some(Linkage::Internal) => {
                                    format!(
                                        "non-static declaration of '{tok_str}' follows static declaration"
                                    )
                                }
                                Some(Linkage::External) => {
                                    format!(
                                        "non-extern declaration of '{tok_str}' follows extern declaration"
                                    )
                                }
                                None => unreachable!(
                                    "no-linkage conflict cannot occur when previous linkage is the same"
                                ),
                            }
                        }
                    },
                    ConflictStatus::Fn => {
                        panic!("variable conflicts should not trigger function redefinition error")
                    }
                };

                return Err(fmt_token_err!(
                    token.location.file_path.display(),
                    token.location.line,
                    token.location.col,
                    tok_str,
                    tok_str.len() - 1,
                    line_content,
                    "{msg}",
                ));
            }
        };

        *ident = resolver.register_ident(ident, state, linkage, duration, &specs.ty);

        if let Some(init) = init {
            resolve_expression(init, ctx, resolver)?;
        }
    }

    Ok(())
}

fn resolve_function(
    f: &mut Function<'_>,
    ctx: &Context<'_>,
    resolver: &mut SymbolResolver,
) -> Result<()> {
    let Function {
        specs,
        ident: (ident, token),
        params,
        body,
    } = f;

    if !resolver.scope.is_at_file_scope() && body.is_some() {
        let tok_str = format!("{token:?}");
        let line_content = ctx.from_src(token.location.line_span);

        return Err(fmt_token_err!(
            token.location.file_path.display(),
            token.location.line,
            token.location.col,
            tok_str,
            tok_str.len() - 1,
            line_content,
            "ISO C forbids nested functions"
        ));
    }

    let mut linkage = match specs.storage {
        Some(StorageClass::Extern) | None => Some(Linkage::External),
        Some(StorageClass::Static) => {
            if !resolver.scope.is_at_file_scope() {
                let tok_str = format!("{token:?}");
                let line_content = ctx.from_src(token.location.line_span);

                return Err(fmt_token_err!(
                    token.location.file_path.display(),
                    token.location.line,
                    token.location.col,
                    tok_str,
                    tok_str.len() - 1,
                    line_content,
                    "invalid storage class for function '{tok_str}'",
                ));
            }

            Some(Linkage::Internal)
        }
    };

    let state = if body.is_some() {
        SymbolState::Defined
    } else {
        SymbolState::Declared
    };

    let ty = specs.ty.clone();

    linkage = match resolver.check_ident_conflict(ident, state, linkage, specs.storage, &ty) {
        Ok(linkage) => linkage,
        Err(status) => {
            let tok_str = format!("{token:?}");
            let line_content = ctx.from_src(token.location.line_span);

            let msg = match status {
                ConflictStatus::Fn => {
                    format!("redefinition of '{tok_str}'")
                }
                ConflictStatus::Linkage(_) => {
                    if specs.storage == Some(StorageClass::Static) {
                        format!("static declaration of '{tok_str}' follows non-static declaration")
                    } else {
                        format!("non-static declaration of '{tok_str}' follows static declaration")
                    }
                }
                ConflictStatus::Var => {
                    unreachable!("function cannot trigger a variable-variable redeclaration")
                }
            };

            return Err(fmt_token_err!(
                token.location.file_path.display(),
                token.location.line,
                token.location.col,
                tok_str,
                tok_str.len() - 1,
                line_content,
                "{msg}",
            ));
        }
    };

    *ident = resolver.register_ident(ident, state, linkage, None, &ty);

    resolver.scope.enter_scope();

    for param in params {
        let Param {
            ty,
            ident: (ident, token),
        } = param;
        let state = SymbolState::Defined;

        if let Err(status) = resolver.check_ident_conflict(ident, state, None, None, ty) {
            debug_assert!(
                status == ConflictStatus::Var,
                "function parameters should only conflict based on variable redeclaration"
            );

            let tok_str = format!("{token:?}");
            let line_content = ctx.from_src(token.location.line_span);

            return Err(fmt_token_err!(
                token.location.file_path.display(),
                token.location.line,
                token.location.col,
                tok_str,
                tok_str.len() - 1,
                line_content,
                "redefinition of parameter '{tok_str}'",
            ));
        }

        *ident = resolver.register_ident(ident, state, None, None, ty);
    }

    if let Some(body) = body {
        resolve_block(body, ctx, resolver)?;
        resolver.scope.reset_to_file_scope();
    } else {
        resolver.scope.exit_scope();
    }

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
            let enter_scope = matches!(&**init, ForInit::Decl(_));
            if enter_scope {
                resolver.scope.enter_scope();
            }

            match &mut **init {
                ForInit::Decl(decl) => match decl {
                    var @ Declaration::Var { .. } => {
                        resolve_variable(var, ctx, resolver)?;
                    }
                    Declaration::Fn(_) => panic!(
                        "`for` loop initial declaration should never be a function declaration"
                    ),
                },
                ForInit::Expr(opt_init) => {
                    if let Some(init) = opt_init {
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

fn resolve_expression(
    expr: &mut Expression<'_>,
    ctx: &Context<'_>,
    resolver: &mut SymbolResolver,
) -> Result<()> {
    match expr {
        Expression::Var {
            ident: (ident, token),
            ..
        } => {
            if let Some(bind_info) = resolver.resolve_ident(ident) {
                *ident = bind_info.canonical;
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
                    "'{tok_str}' undeclared"
                ));
            }

            Ok(())
        }
        Expression::Cast { expr, .. } | Expression::Unary { expr, .. } => {
            resolve_expression(expr, ctx, resolver)
        }
        Expression::Binary { lhs, rhs, .. } => {
            resolve_expression(lhs, ctx, resolver)?;
            resolve_expression(rhs, ctx, resolver)
        }
        Expression::Assignment {
            lvalue,
            rvalue,
            token,
            ..
        } => {
            if let Expression::Var { .. } = **lvalue {
                resolve_expression(lvalue, ctx, resolver)?;
                resolve_expression(rvalue, ctx, resolver)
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
                    "lvalue required as left operand of assignment"
                ))
            }
        }
        Expression::Conditional {
            cond,
            second,
            third,
            ..
        } => {
            resolve_expression(cond, ctx, resolver)?;
            resolve_expression(second, ctx, resolver)?;
            resolve_expression(third, ctx, resolver)
        }
        Expression::FnCall {
            ident: (ident, token),
            args,
            ..
        } => {
            if let Some(info) = resolver.resolve_ident(ident) {
                *ident = info.canonical;

                for expr in args {
                    resolve_expression(expr, ctx, resolver)?;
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
                    "implicit declaration of function '{tok_str}'"
                ));
            }

            Ok(())
        }
        Expression::Constant(_) => Ok(()),
    }
}
