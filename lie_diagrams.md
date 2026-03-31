## Lie Group relationships

```mermaid
flowchart TB
    %% Define styles for different node types
    classDef manifold fill:#e3f2fd,stroke:#1976d2,stroke-width:2px,rx:8,ry:8,color:#1a1a1a
    classDef algebra fill:#fff3e0,stroke:#f57c00,stroke-width:2px,rx:8,ry:8,color:#1a1a1a
    classDef tangent fill:#e8f5e9,stroke:#388e3c,stroke-width:2px,rx:8,ry:8,color:#1a1a1a
    classDef jacobian fill:#fce4ec,stroke:#d81b60,stroke-width:2px,rx:8,ry:8,color:#1a1a1a
    classDef point fill:#f3e5f5,stroke:#8e24aa,stroke-width:2px,rx:8,ry:8,color:#1a1a1a
    classDef action fill:#fffde7,stroke:#fbc02d,stroke-width:2px,rx:8,ry:8,color:#1a1a1a
    classDef actionpt fill:#f89de7,stroke:#354da6,stroke-width:2px,rx:8,ry:8,color:#1a1a1a

    subgraph Lie_Algebra["Algebra Space"]
        direction TB
        AlgebraT["AlgebraT"]:::algebra
        TangentT["TangentT"]:::tangent

        AlgebraT -->|"vee"| TangentT
        TangentT -->|"hat"| AlgebraT
    end

    subgraph Lie_Group["Manifold Space"]
        direction TB
        ManifoldT["ManifoldT"]:::manifold

        TangentT -->|"Exp"| ManifoldT
        AlgebraT -->|"exp"| ManifoldT
        ManifoldT -->|"log"| AlgebraT
        ManifoldT -->|"Log"| TangentT
    end

    subgraph Jacobians["Jacobian Space"]
        direction TB
        JacobianT["JacobianT"]:::jacobian
        ActManifold["ActJacobianManifoldT"]:::action
        ActPoint["ActJacobianPointT"]:::actionpt
        TangentT  -->|"right_jacobian"| JacobianT
        TangentT  -->|"right_jacobian_inv"| JacobianT
        TangentT  -->|"left_jacobian"| JacobianT
        TangentT  -->|"left_jacobian_inv"| JacobianT
        ManifoldT  -->|"adjoint"| JacobianT

    end

    subgraph Actions["Point Space"]
        direction LR
        PointT["PointT"]:::point

        ManifoldT -.->|"composition"| PointT

        PointT & ManifoldT-->|"point_jacobian_wrt_manifold"| ActManifold
        PointT & ManifoldT -->|"point_jacobian_wrt_point"| ActPoint
    end

    ManifoldT -.->|"composition"| ManifoldT

    style ManifoldT fill:#bbdefb,stroke:#1565c0,stroke-width:3px
    style AlgebraT fill:#ffe0b2,stroke:#e65100,stroke-width:3px
    style TangentT fill:#c8e6c9,stroke:#2e7d32,stroke-width:3px
    style JacobianT fill:#f8bbd0,stroke:#ad1457,stroke-width:3px
    style PointT fill:#e1bee7,stroke:#6a1b9a,stroke-width:3px
    style ActManifold fill:#ffa200,stroke:#f9a0ff,stroke-width:3px
    style ActPoint fill:#ffffff,stroke:#f9a825,stroke-width:3px
```

&nbsp;

## Wrapper

`LieWrapper` is the core component the Lie interface. It is always a transparent representation
of its underlying type. We use the Wrapper helper to contextualize the wrapped type in its Lie Group.

```rust
#[repr(transparent)]
#[derive(Default, PartialEq, Eq, Clone, Copy)]
pub struct Wrapper<T, LieGroup, LiePart> {
    pub inner: T,
    _pd1: PhantomData<(LieGroup, LiePart)>,
}

```

Where `LieGroup` is the struct that has implemented `LieTrait`, and `LiePart` is the type within the
group that represents that mathematical entity.

The wrapped element `T` gets extracted from type
definitions that `LieGroup` has defined implementing `LieTrait`. This is achieved with the helper types,
which the user is meant to use.

```rust

// underlying type is in this case a 4x4 nalgebra matrix.
let identity_se3 = ManifoldW::<SE3>::identity(); 

// underlying type is in this case a 3x3 nalgebra matrix. 
let identity_so3 = ManifoldW::<SO3>::identity();

// underlying type is in this case a 3x3 nalgebra matrix. 
let mut identity_se2 = ManifoldW::<SE2>::identity();

// They have the same underlying type, why not?
identity_se2 = identity_so3; // ERROR. You should not be converting elements outside of its context.
```

These Wrapper types should be the ones that you use to convert around your `LieGroup` into its different `LieParts`.

#### Basic operations

Thus, there is no need to track the unerlying type when using `LieParts` in the same `LieGroup`. Lets see some examples:

```rust
// Around the world in SE3

let zero_at_epsilon = TangentW<SE3>::zeros();
let lie_algebra_identity : AlgebraW<SE3> = zero_at_epsilon.vee();
let manifold_identity: ManifoldW<SE3> = zero_at_epsilon.Log();
let manifold_identiy_again : ManifoldW<SE3> = lie_algebra_identity.log();

// Lets get back

let lie_algebra_identity_back : AlgebraW<SE3> = manifold_identity.log();
let zero_at_epsilon = lie_algebra_identity_back.hat();
let zero_at_epsilon =  manifold_identiy.Log();

// Other entities:

let adjoint_matrix: JacobianW<SE3> = manifold_identiy.adjoint_matrix();
let left_jacobian: JacobianW<SE3> = zero_at_epsilon.left_jacobian();
let right_jacobian: JacobianW<SE3> = zero_at_epsilon.right_jacobian();
let right_jacobian_inv: JacobianW<SE3> = zero_at_epsilon.right_jacobian_inv();
let left_jacobian_inv: JacobianW<SE3> = zero_at_epsilon.left_jacobian_inv();

// Point Composition
let point = PointW<SE3>::new(<SE3 as LieTrait>::PointT::new(1.0, 1.0, 1.0));

let point_transformed = manifold_identiy * point;
let point_transformed *= manifold_identiy;

// Manifold Composition, Should be still identity
let manifold_transformed = manifold_idtentiy * manifold_idtentiy_again; 

```

#### Composition

This library overloads multiplication for composition, regardless of what the group actually calls for. When a `LieGroup` defines its `LieTraits` it selects the `CompositionT` type that
implements `CompositionTrait` this will in turn be used to resolve composition on `Mult`.

```rust

// Point Composition
let point = PointW<SE3>::new(<SE3 as LieTrait>::PointT::new(1.0, 1.0, 1.0));

let point_transformed = manifold_identiy * point;
let point_transformed *= manifold_identiy;

// Manifold Composition, Should be still identity
let manifold_transformed = manifold_idtentiy * manifold_idtentiy_again; 
```

Therefore, `ManifoldT * ManifoldT` ***might not always be the same*** `ManifoldW * ManifoldW`. Only multiplicative groups will satisfy this condition.

## Creating Lie groups

The second pilar of this component is the `LieTrait` supertrait. It defines the behaviour of the monadic system interactions withing a Lie group, and the functions
within it.

```mermaid

flowchart TB
  AlgebraT -->|"vee"| TangentT


```

## Relationship with wrapper and underlying class
