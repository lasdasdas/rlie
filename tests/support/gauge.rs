use std::error::Error;
use std::fmt;
use std::path::Path;

use rlie::io::parse_to_solver;
use rlie::solvers::graph::Graph;
use rlie::vertices::vertex::DynVertexId;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GaugePinError {
    EmptyGraph,
    MissingVertex(DynVertexId),
}

impl fmt::Display for GaugePinError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyGraph => f.write_str("dataset contains no vertices"),
            Self::MissingVertex(id) => {
                write!(
                    f,
                    "missing minimum vertex {} for gauge pinning",
                    id.as_usize()
                )
            }
        }
    }
}

impl Error for GaugePinError {}

#[allow(dead_code)]
pub fn min_gauge_vertex_id(graph: &Graph) -> Result<DynVertexId, GaugePinError> {
    graph
        .vertices()
        .map(|(id, _)| id)
        .min()
        .ok_or(GaugePinError::EmptyGraph)
}

#[allow(dead_code)]
pub fn pin_min_vertex_gauge(graph: &mut Graph) -> Result<DynVertexId, GaugePinError> {
    let gauge_min = min_gauge_vertex_id(graph)?;
    graph
        .vertex_mut(gauge_min)
        .ok_or(GaugePinError::MissingVertex(gauge_min))?
        .optimizable(false);
    Ok(gauge_min)
}

#[allow(dead_code)]
pub fn load_pinned_g2o(path: impl AsRef<Path>) -> Result<Graph, Box<dyn Error>> {
    let mut graph = parse_to_solver(path.as_ref())?;
    pin_min_vertex_gauge(&mut graph)?;
    Ok(graph)
}
