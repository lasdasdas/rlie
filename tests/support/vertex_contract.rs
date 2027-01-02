#![allow(dead_code)]

use nalgebra as na;
use rlie::io::IO;
use rlie::solvers::graph::{Graph, GraphError};
use rlie::vertices::vertex::{BoxedVertex, DynVertexId, VertexId, VertexMeta, VertexTrait};

pub trait VertexFixture {
    type Vertex: VertexTrait + Clone + Send + Sync + 'static;

    fn make(optimizable: bool) -> Self::Vertex;
    fn sample_delta() -> na::DVector<f64>;
    fn expected_optim_size() -> usize;

    fn io_roundtrip_line() -> Option<String> {
        None
    }
}

fn assert_state_close(a: &dyn VertexTrait, b: &dyn VertexTrait, tol: f64, ctx: &str) {
    let d = a.cmp(b);
    assert!(d.is_finite(), "{ctx}: cmp produced non-finite distance");
    assert!(d <= tol, "{ctx}: expected distance <= {tol}, got {d}");
}

fn boxed<V: VertexTrait + Clone + Send + Sync + 'static>(v: &V) -> BoxedVertex {
    Box::new(v.clone()) as BoxedVertex
}

pub fn check_vertex_contract<VF: VertexFixture>(label: &str) {
    let optim = VF::expected_optim_size();
    let delta = VF::sample_delta();
    assert_eq!(
        delta.len(),
        optim,
        "{label}: sample_delta length must match expected_optim_size"
    );

    let mut v = VF::make(true);
    assert!(v.is_optimizable(), "{label}: expected optimizable vertex");
    assert_eq!(v.get_optim_size(), optim, "{label}: optim size mismatch");
    v.optimizable(false);
    assert!(
        !v.is_optimizable(),
        "{label}: optimizable flag should update"
    );
    v.optimizable(true);
    assert!(
        v.is_optimizable(),
        "{label}: optimizable flag should round-trip"
    );

    let b1 = boxed(&v);
    assert!(
        v.is_same_type(b1.as_ref() as &dyn VertexTrait),
        "{label}: clone_as_box must preserve type"
    );
    let b2 = b1.clone_as_box();
    assert!(
        (b1.as_ref() as &dyn VertexTrait).is_same_type(b2.as_ref() as &dyn VertexTrait),
        "{label}: cloned box type mismatch"
    );
    assert_state_close(
        &v,
        b1.as_ref() as &dyn VertexTrait,
        1e-12,
        &format!("{label}: clone state"),
    );

    let mut owned = VF::make(true);
    let mut viewed = owned.clone();
    owned.delta_update(&delta);
    viewed.delta_update_view(delta.as_view());
    assert_state_close(
        &owned,
        &viewed,
        1e-12,
        &format!("{label}: view vs owned delta"),
    );

    let mut cached = VF::make(true);
    let mut direct = cached.clone();
    direct.delta_update(&delta);
    cached.delta_cache_c(&delta);
    cached.delta_update_c();
    assert_state_close(&direct, &cached, 1e-12, &format!("{label}: cached delta"));

    let mut fixed = VF::make(false);
    assert!(
        !fixed.is_optimizable(),
        "{label}: fixed vertex should report non-optimizable"
    );
    let before = fixed.clone();
    fixed.delta_update(&delta);
    let moved = before.cmp(&fixed as &dyn VertexTrait);
    assert!(
        moved > 0.0,
        "{label}: delta_update should move state even when not optimizable"
    );

    let original = VF::make(true);
    let mut mutated = original.clone();
    mutated.delta_update(&delta);
    let mut buf = Vec::new();
    let backed = original.backup_into(&mut buf);
    assert!(
        backed,
        "{label}: backup_into should serialize supported vertex state"
    );
    assert!(
        !buf.is_empty(),
        "{label}: backup buffer should not be empty"
    );
    let next = mutated.restore_from(&buf, 0);
    assert_eq!(
        next,
        buf.len(),
        "{label}: restore_from should consume backup"
    );
    assert_state_close(
        &original,
        &mutated,
        1e-12,
        &format!("{label}: backup/restore"),
    );
}

pub fn check_vertex_graph_contract<VF: VertexFixture>(label: &str) {
    let mut graph = Graph::default();
    let id0: VertexId<VF::Vertex> = graph.add_vertex(VF::make(true)).unwrap();
    let id1: VertexId<VF::Vertex> = graph
        .insert_vertex(
            VertexId::<VF::Vertex>::from_raw(10),
            Box::new(VF::make(false)),
        )
        .unwrap();
    assert_eq!(id1.as_usize(), 10);

    let v0 = graph.vertex(id0).expect("typed vertex should exist");
    assert!(v0.is_optimizable(), "{label}: v0 should be optimizable");
    assert_eq!(
        v0.get_optim_size(),
        VF::expected_optim_size(),
        "{label}: graph vertex size"
    );

    let v1 = graph.vertex(id1).expect("inserted vertex should exist");
    assert!(!v1.is_optimizable(), "{label}: v1 should be fixed");

    let erased: DynVertexId = id0.erased();
    assert!(
        graph.vertex(erased).is_some(),
        "{label}: erased access should work"
    );

    let typed = graph
        .try_vertex::<VF::Vertex>(id0)
        .expect("typed access should work");
    assert_eq!(typed.get_optim_size(), VF::expected_optim_size());
    let typed_mut = graph
        .try_vertex_mut::<VF::Vertex>(id0)
        .expect("typed mut access should work");
    typed_mut.optimizable(true);

    let raw_ids: Vec<usize> = graph.vertices().map(|(id, _)| id.as_usize()).collect();
    assert_eq!(
        raw_ids,
        vec![id0.as_usize(), id1.as_usize()],
        "{label}: vertex iteration order"
    );

    // Wrong-type access (use a type different from the fixture).
    let is_se2 = std::any::TypeId::of::<VF::Vertex>()
        == std::any::TypeId::of::<rlie::vertices::vertex::SE2Vertex>();
    if is_se2 {
        let wrong = graph.try_vertex::<rlie::vertices::vertex::SE3Vertex>(
            rlie::vertices::vertex::VertexId::<rlie::vertices::vertex::SE3Vertex>::from_raw(
                erased.as_usize(),
            ),
        );
        let err = wrong
            .err()
            .unwrap_or_else(|| panic!("{label}: wrong-type access should fail"));
        assert!(
            matches!(err, GraphError::VertexPayloadTypeMismatch { .. }),
            "{label}: wrong-type error variant: {err}"
        );
    } else {
        let wrong = graph.try_vertex::<rlie::vertices::vertex::SE2Vertex>(
            rlie::vertices::vertex::VertexId::<rlie::vertices::vertex::SE2Vertex>::from_raw(
                erased.as_usize(),
            ),
        );
        let err = wrong
            .err()
            .unwrap_or_else(|| panic!("{label}: wrong-type access should fail"));
        assert!(
            matches!(err, GraphError::VertexPayloadTypeMismatch { .. }),
            "{label}: wrong-type error variant: {err}"
        );
    }

    // Duplicate id.
    let dup = graph.insert_vertex(id0, Box::new(VF::make(true)));
    assert!(
        matches!(dup, Err(GraphError::DuplicateVertex { .. })),
        "{label}: duplicate insert should fail"
    );

    // Snapshot captures state.
    let snap = graph.snapshot();
    assert!(
        snap.contains_key(&id0.as_usize()),
        "{label}: snapshot missing v0"
    );
    assert!(
        snap.contains_key(&id1.as_usize()),
        "{label}: snapshot missing v1"
    );

    // Backup/restore round-trip via trait on graph-stored vertex.
    let delta = VF::sample_delta();
    let before: BoxedVertex = Box::new(graph.try_vertex::<VF::Vertex>(id0).unwrap().clone());
    let mut backup = Vec::new();
    assert!(
        graph.vertex(id0).unwrap().backup_into(&mut backup),
        "{label}: graph vertex backup"
    );
    graph.vertex_mut(id0).unwrap().delta_update(&delta);
    let after: BoxedVertex = Box::new(graph.try_vertex::<VF::Vertex>(id0).unwrap().clone());
    let moved = (before.as_ref() as &dyn VertexTrait).cmp(after.as_ref() as &dyn VertexTrait);
    assert!(moved > 0.0, "{label}: mutation should change state");
    let next = graph.vertex_mut(id0).unwrap().restore_from(&backup, 0);
    assert_eq!(next, backup.len(), "{label}: restore consumed bytes");
    let restored = graph.vertex(id0).unwrap();
    assert_state_close(
        before.as_ref() as &dyn VertexTrait,
        restored,
        1e-12,
        &format!("{label}: graph restore"),
    );
}

pub fn check_vertex_io_contract<VF: VertexFixture>(label: &str)
where
    VF::Vertex: IO,
{
    let Some(line) = VF::io_roundtrip_line() else {
        return;
    };
    let expected_id: usize = line
        .split_whitespace()
        .nth(1)
        .unwrap_or_else(|| panic!("{label}: io line missing id token"))
        .parse()
        .unwrap_or_else(|_| panic!("{label}: io line id is not usize"));
    let (id, parsed) = <VF::Vertex as IO>::read(&line).unwrap_or_else(|e| {
        panic!("{label}: IO::read failed: {e}");
    });
    assert_eq!(id, expected_id, "{label}: parsed id mismatch");
    let parsed: Box<VF::Vertex> = parsed;
    assert_eq!(
        parsed.get_optim_size(),
        VF::expected_optim_size(),
        "{label}: parsed optim size"
    );
    assert!(
        parsed.is_optimizable(),
        "{label}: parsed vertex should default optimizable"
    );
    let (id2, parsed2) = <VF::Vertex as IO>::read(&line).unwrap();
    assert_eq!(
        id2, expected_id,
        "{label}: parsed id mismatch on second parse"
    );
    let parsed2: Box<VF::Vertex> = parsed2;
    assert_state_close(
        parsed.as_ref(),
        parsed2.as_ref(),
        1e-12,
        &format!("{label}: io parse deterministic"),
    );
}

macro_rules! vertex_contract_tests {
    ($name:ident, $fixture:ty $(, $io_test:ident)?) => {
        mod $name {
            use super::vertex_contract;

            #[test]
            fn contract() {
                vertex_contract::check_vertex_contract::<$fixture>(stringify!($name));
            }

            #[test]
            fn graph_contract() {
                vertex_contract::check_vertex_graph_contract::<$fixture>(stringify!($name));
            }

            $(
                #[test]
                fn $io_test() {
                    vertex_contract::check_vertex_io_contract::<$fixture>(stringify!($name));
                }
            )?
        }
    };
}
