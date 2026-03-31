## Lie Group relationships

```mermaid
flowchart TD
    ActJacobianManifoldT
    ActJacobianPointT
    AlgebraT
    JacobianT
    ManifoldT
    PointT
    TangentT

      

    MP[ ]:::empty
    style MP fill:#d3d3d3,stroke:#a9a9a9,width:10px,height:10px

    MP2[ ]:::empty
    style MP2 fill:#d3d3d3,stroke:#a9a9a9,width:10px,height:10px

    TangentT -->|Exp| ManifoldT
    AlgebraT -->|exp| ManifoldT
    ManifoldT -->|log| AlgebraT
    ManifoldT -->|Log| TangentT
    AlgebraT -->|vee| TangentT
    TangentT -->|hat| AlgebraT
    TangentT -->|right_jacobian| JacobianT
    TangentT -->|right_jacobian_inv| JacobianT
    TangentT -->|left_jacobian| JacobianT
    TangentT -->|left_jacobian_inv| JacobianT

    PointT --- MP
    ManifoldT --- MP
    MP -->|point_jacobian_wrt_manifold| ActJacobianManifoldW

    PointT --- MP2
    ManifoldT --- MP2
    MP2 -->|point_jacobian_wrt_point| ActJacobianPointT

```

## Interfaces expected underlying class

## Relationship with wrapper and underlying class
