use rlie::edges::edge::BoxedEdge;
use rlie::solvers::graph::Graph;
use rlie::vertices::vertex::{BoxedVertex, DynVertexId, EdgeId};

#[allow(dead_code)]
pub fn build_graph(
    vertices: impl IntoIterator<Item = (DynVertexId, BoxedVertex)>,
    edges: impl IntoIterator<Item = (EdgeId<()>, BoxedEdge)>,
) -> Graph {
    let mut graph = Graph::default();
    for (id, v) in vertices {
        graph.insert_vertex(id, v).unwrap();
    }
    for (id, e) in edges {
        graph.insert_edge(id, e).unwrap();
    }
    graph
}
