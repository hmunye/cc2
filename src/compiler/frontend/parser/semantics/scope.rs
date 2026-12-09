/// Tracks lexical scopes during _AST_ traversal.
#[derive(Debug)]
pub struct Scope {
    /// Stack of currently active scope IDs.
    pub active_scopes: Vec<usize>,
    /// Next scope ID to assign.
    pub next_scope: usize,
}

impl Scope {
    pub const FILE_SCOPE: usize = 0;

    #[must_use]
    pub fn new() -> Self {
        Scope {
            active_scopes: vec![Self::FILE_SCOPE],
            next_scope: Self::FILE_SCOPE + 1,
        }
    }

    pub fn enter_scope(&mut self) {
        let scope = self.next_scope;
        self.next_scope += 1;

        self.active_scopes.push(scope);
    }

    /// # Panics
    ///
    /// Panics if no scope is active.
    pub fn exit_scope(&mut self) -> usize {
        debug_assert!(!self.is_at_file_scope(), "attempting to exit file scope");

        self.active_scopes
            .pop()
            .expect("scope stack must not be empty")
    }

    #[allow(unused)]
    pub fn reset_to_file_scope(&mut self) {
        // NOTE: `FILE_SCOPE` always remains active.
        self.active_scopes.truncate(1);
    }

    /// # Panics
    ///
    /// Panics if no scope is active.
    pub fn current_scope(&self) -> usize {
        *self
            .active_scopes
            .last()
            .expect("scope stack must never be empty")
    }

    pub const fn is_at_file_scope(&self) -> bool {
        self.active_scopes.len() == 1
    }
}

impl Default for Scope {
    fn default() -> Self {
        Self::new()
    }
}
