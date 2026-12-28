use std::collections::HashMap;

/// Deterministic variable layout for linearization/assembly.
#[allow(clippy::redundant_pub_crate)]
#[derive(Clone, Debug, Default)]
pub(crate) struct VertexLayout {
    pub ids: Vec<usize>,
    pub offsets: HashMap<usize, usize>,
    pub dims: HashMap<usize, usize>,
    pub total_dof: usize,
}

impl VertexLayout {
    #[must_use]
    pub(crate) fn offset(&self, id: usize) -> Option<usize> {
        self.offsets.get(&id).copied()
    }

    #[must_use]
    pub(crate) fn dim(&self, id: usize) -> Option<usize> {
        self.dims.get(&id).copied()
    }
}
