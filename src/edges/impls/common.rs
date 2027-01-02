macro_rules! lie_edge_mode_aliases {
    (
        $Family:ident<T, Mode>,
        analytic: $Analytic:ident, $doc_analytic:literal,
        autodiff: $Autodiff:ident, $doc_autodiff:literal,
        se3: $Se3A:ident, $doc_se3a:literal, $Se3D:ident, $doc_se3d:literal,
        se2: $Se2A:ident, $doc_se2a:literal, $Se2D:ident, $doc_se2d:literal $(,)?
    ) => {
        #[doc = $doc_analytic]
        pub type $Analytic<T> = $Family<T, $crate::edges::edge::Analytic>;
        #[doc = $doc_autodiff]
        pub type $Autodiff<T> = $Family<T, $crate::edges::edge::Autodiff>;

        #[doc = $doc_se3a]
        pub type $Se3A =
            $Family<$crate::lie_types::groups::se3::SE3, $crate::edges::edge::Analytic>;
        #[doc = $doc_se3d]
        pub type $Se3D =
            $Family<$crate::lie_types::groups::se3::SE3, $crate::edges::edge::Autodiff>;

        #[doc = $doc_se2a]
        pub type $Se2A =
            $Family<$crate::lie_types::groups::se2::SE2, $crate::edges::edge::Analytic>;
        #[doc = $doc_se2d]
        pub type $Se2D =
            $Family<$crate::lie_types::groups::se2::SE2, $crate::edges::edge::Autodiff>;
    };
}
pub(crate) use lie_edge_mode_aliases;
