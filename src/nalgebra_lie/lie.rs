// Legacy experimental module; kept for reference (see review C9).
#![allow(non_snake_case)]

use nalgebra as na;

pub type SSMatrix<T, const D: usize> = na::SMatrix<T, D, D>;
pub type SSCMatrix<T, const D: usize> = na::SMatrix<na::Complex<T>, D, D>;

pub fn generic_exp<T: na::ComplexField + Copy, const D: usize>(
    A: &na::SMatrix<T, D, D>,
) -> na::SMatrix<T, D, D> {
    let Ad = na::DMatrix::<T>::from_iterator(D, D, A.iter().copied());

    let exp = Ad.exp();

    na::SMatrix::<T, D, D>::from_iterator_generic(
        na::Const::<D>,
        na::Const::<D>,
        exp.iter().copied(),
    )
}

pub fn generic_schur<T: na::ComplexField + Copy, const D: usize>(
    A: &na::SMatrix<T, D, D>,
) -> (na::SMatrix<T, D, D>, na::SMatrix<T, D, D>) {
    let Ac = na::DMatrix::<T>::from_iterator(D, D, A.iter().copied());

    //TODO: do check
    let (q1, t1) = Ac.schur().unpack();

    let T = na::SMatrix::<T, D, D>::from_iterator_generic(
        na::Const::<D>,
        na::Const::<D>,
        t1.iter().copied(),
    );

    let Q = na::SMatrix::<T, D, D>::from_iterator_generic(
        na::Const::<D>,
        na::Const::<D>,
        q1.iter().copied(),
    );
    (Q, T)
}

pub fn matrixsqroot_pd<const D: usize, T: na::ComplexField + Copy>(
    Ac: na::SMatrix<T, D, D>,
) -> na::SMatrix<T, D, D> {
    let chol = na::Cholesky::new(Ac)
        .unwrap_or_else(|| panic!("matrix must be positive definite for Cholesky decomposition"));
    let l = chol.l();
    l.transpose()
}

pub fn matrixsqroot<const D: usize, T: na::ComplexField + Copy>(
    Ac: &na::SMatrix<T, D, D>,
) -> na::SMatrix<T, D, D> {
    //
    // Schur square root 6.3 - Functions of Matrices, Theory and Computation - Higham
    //

    let (Q, T) = generic_schur(Ac);

    // TODO, use map diagonal?
    //let mut U =  na::SMatrix::<T,D,D>::from_diagonal(T.diagonal().map(|x| x.sqrt()));
    let mut U = na::SMatrix::<T, D, D>::identity();
    for i in 0..D {
        U[(i, i)] = T[(i, i)].sqrt();
    }

    for j in 1..D {
        for i in 0..j {
            let mut acc = T::zero();
            for k in i + 1..j - 1 {
                acc += U[(i, k)] * U[(k, j)];
            }
            U[(i, j)] = (T[(i, j)] - acc) / (U[(i, i)] + U[(j, j)]);
        }
    }
    Q * U * Q.adjoint()
}

pub fn rmfun<const D: usize>(
    A: na::SMatrix<na::Complex<f64>, D, D>,
    m: usize,
) -> na::SMatrix<na::Complex<f64>, D, D> {
    //
    // Padé Approximation 11.18 - Functions of Matrices, Theory and Computation
    //

    // https://pomax.github.io/bezierinfo/legendre-gauss.html
    // or
    // TABLE OF THE ZEROS OF THE LEGENDRE POLYNOMIALS
    // OF ORDER 1-16 AND THE WEIGHT COEFFICIENTS
    // FOR GAUSS' MECHANICAL QUADRATURE
    // FORMULA
    // ARNOLD N. LOWAN, NORMAN DAVIDS AND ARTHUR LEVENSON

    // alpha are weights
    let alpha_lut: Vec<Vec<f64>> = vec![
        vec![1.0, 1.0],
        vec![0.8888888888888888, 0.5555555555555556, 0.5555555555555556],
        vec![
            0.6521451548625461,
            0.6521451548625461,
            0.3478548451374538,
            0.3478548451374538,
        ],
        vec![
            0.5688888888888889,
            0.4786286704993665,
            0.4786286704993665,
            0.2369268850561891,
            0.2369268850561891,
        ],
        vec![
            0.3607615730481386,
            0.3607615730481386,
            0.467913934572691,
            0.467913934572691,
            0.1713244923791704,
            0.1713244923791704,
        ],
        vec![
            0.4179591836734694,
            0.3818300505051189,
            0.3818300505051189,
            0.2797053914892766,
            0.2797053914892766,
            0.1294849661688697,
            0.1294849661688697,
        ],
        vec![
            0.362683783378362,
            0.362683783378362,
            0.3137066458778873,
            0.3137066458778873,
            0.2223810344533745,
            0.2223810344533745,
            0.1012285362903763,
            0.1012285362903763,
        ],
    ];
    // Beta are nodes
    let beta_lut: Vec<Vec<f64>> = vec![
        vec![-0.5773502691896257, 0.5773502691896257],
        vec![0.0000000000000000, -0.7745966692414834, 0.7745966692414834],
        vec![
            -0.3399810435848563,
            0.3399810435848563,
            -0.8611363115940526,
            0.8611363115940526,
        ],
        vec![
            0.0000000000000000,
            -0.5384693101056831,
            0.5384693101056831,
            -0.906179845938664,
            0.906179845938664,
        ],
        vec![
            0.6612093864662645,
            -0.6612093864662645,
            -0.2386191860831969,
            0.2386191860831969,
            -0.932469514203152,
            0.932469514203152,
        ],
        vec![
            0.0000000000000000,
            0.4058451513773972,
            -0.4058451513773972,
            -0.7415311855993945,
            0.7415311855993945,
            -0.9491079123427585,
            0.9491079123427585,
        ],
        vec![
            -0.1834346424956498,
            0.1834346424956498,
            -0.525532409916329,
            0.525532409916329,
            -0.7966664774136267,
            0.7966664774136267,
            -0.9602898564975363,
            0.9602898564975363,
        ],
    ];

    // The table on Higram starts in the index 2
    // we correct for that here.
    let alpha = &alpha_lut[m - 2];
    let beta = &beta_lut[m - 2];

    //https://math.stackexchange.com/questions/1544918/gaussian-quadrature-with-a-to-0-1-reference-domain-instead-of-a-1-1-ref
    // we shift from domain [-1, 1] -> +1 [0, 2] - > *0.5 [0,1]
    (0..m).fold(na::SMatrix::<na::Complex<f64>, D, D>::zeros(), |acc, i| {
        let alpha_shifted = 0.5 * alpha[i];
        let beta_shifted = 0.5 * beta[i] + 0.5;
        acc + A.scale(alpha_shifted)
            * (na::SMatrix::<na::Complex<f64>, D, D>::identity() + A.scale(beta_shifted))
                .try_inverse()
                .unwrap_or_else(|| panic!("logpade inverse failed"))
    })
}
pub fn generic_log<const D: usize>(A: &na::SMatrix<f64, D, D>) -> na::SMatrix<f64, D, D> {
    //
    // Inverse Scaling and Squaring Method 11.5 on Higham's book
    //

    let m: usize;
    let mut k = 0;
    let mut p = 0;

    let thetas: Vec<f64> = vec![
        1.10e-5, 1.82e-3, 1.62e-2, 5.39e-2, 1.14e-1, 1.87e-1, 2.64e-1, 3.40e-1, 4.11e-1, 4.75e-1,
    ];

    let Ac = na::SMatrix::<na::Complex<f64>, D, D>::from_iterator(
        A.iter().map(|&x| na::Complex::new(x, 0.0)),
    );

    let (Q, mut T) = generic_schur(&Ac);

    loop {
        let tau = norm1(T - na::SMatrix::<na::Complex<f64>, D, D>::identity());
        if tau < thetas[6] {
            p += 1;
            //TODO maybe bisect?
            let j1 = (2..=6).find(|&i| tau <= thetas[i]).unwrap_or(6);
            let j2 = (2..=6).find(|&i| tau / 2.0 <= thetas[i]).unwrap_or(2);

            if j1 - j2 <= 1 || p == 2 {
                m = j1;
                break;
            }
        }
        T = matrixsqroot(&T);

        k += 1;
    }

    let U = rmfun(T - na::SMatrix::<na::Complex<f64>, D, D>::identity(), m);
    let ret = Q.scale(f64::from(2_u16.pow(k))) * U * Q.adjoint();

    na::SMatrix::<f64, D, D>::from_iterator(ret.iter().map(|&x| x.re))
}

fn norm1<const N: usize>(a: SSCMatrix<f64, N>) -> f64 {
    let mut max = 0.0_f64;
    //TODO review cols vs rows
    for i in 0..N {
        let val = a.column(i).map(|x| x.norm()).sum();
        max = max.max(val)
    }
    max
}
