#include <iostream>
#include <vector>
#include <cassert>
#include <fstream>
#include <iomanip>
#include <filesystem>
#include <Eigen/Dense>
#include <sophus/se3.hpp>
#include <sophus/so3.hpp>

namespace fs = std::filesystem;

template<typename TauT, typename MatT>
void writeResults(const std::string& filename,
                  const std::vector<TauT>& taus,
                  const std::vector<MatT>& mats) {
    assert(taus.size() == mats.size());

    std::ofstream file(filename);
    file << std::fixed << std::setprecision(10);

    for (size_t k = 0; k < taus.size(); ++k) {
        const TauT& tau = taus[k];
        const MatT& M   = mats[k];

        for (int r = 0; r < tau.rows(); ++r) {
            for (int c = 0; c < tau.cols(); ++c) {
                file << tau(r,c);
                if (r < tau.rows()-1 || c < tau.cols()-1) file << ",";
            }
        }
        file << "\n";

        for (int r = 0; r < M.rows(); ++r) {
            for (int c = 0; c < M.cols(); ++c) {
                file << M(r,c);
                if (r < M.rows()-1 || c < M.cols()-1) file << ",";
            }
        }
        file << "\n";
    }
}

void test_se3() {
    std::vector<Eigen::Matrix<double,6,1>> taus(10);
    taus[0]  << 0,0,0, 0,0,0;
    taus[1]  << 0,0,0, M_PI/2,0,0;
    taus[2]  << 0,0,0, 0,M_PI/2,0;
    taus[3]  << 0,0,0, 0,0,M_PI/2;
    taus[4]  << 0,0,0, M_PI,0,0;
    taus[5]  << 0,0,0, 0,M_PI,0;
    taus[6]  << 0,0,0, 0,0,M_PI;
    taus[7]  << 1.0,0.5,-0.3, 0.1,-0.2,0.3;
    taus[8]  << -0.8,0.3,1.2, -0.5,0.7,-0.2;
    taus[9]  << 0.6,-0.9,0.2, 0.25,0.4,0.1;

    std::vector<Eigen::Matrix<double,6,6>> rightJ(10), rightJInv(10), leftJ(10), leftJInv(10), adj(10);

    for (size_t i = 0; i < taus.size(); ++i) {
        Eigen::Matrix<double,6,1> tau = taus[i];
        Eigen::Matrix<double,6,6> Jr  = Sophus::SE3d::leftJacobian(-tau);
        Eigen::Matrix<double,6,6> Jl  = Sophus::SE3d::leftJacobian(tau);
        Eigen::Matrix<double,6,6> Ad  = Sophus::SE3d::exp(tau).Adj();
        rightJ[i]    = Jr;
        rightJInv[i] = Jr.inverse();
        leftJ[i]     = Jl;
        leftJInv[i]  = Jl.inverse();
        adj[i]       = Ad;
    }
    
    fs::create_directories("data_se3");
    writeResults("data_se3/right_jacobians.csv", taus, rightJ);
    writeResults("data_se3/right_jacobians_inv.csv", taus, rightJInv);
    writeResults("data_se3/left_jacobians.csv", taus, leftJ);
    writeResults("data_se3/left_jacobians_inv.csv", taus, leftJInv);
    writeResults("data_se3/adjoints.csv", taus, adj);
}

void test_so3() {
    std::vector<Eigen::Vector3d> omegas(10);
    omegas[0]  << 0, 0, 0;
    omegas[1]  << M_PI/2, 0, 0;
    omegas[2]  << 0, M_PI/2, 0;
    omegas[3]  << 0, 0, M_PI/2;
    omegas[4]  << M_PI, 0, 0;
    omegas[5]  << 0, M_PI, 0;
    omegas[6]  << 0, 0, M_PI;
    omegas[7]  << 0.1, -0.2, 0.3;
    omegas[8]  << -0.5, 0.7, -0.2;
    omegas[9]  << 0.25, 0.4, 0.1;

    std::vector<Eigen::Matrix3d> rightJ(10), rightJInv(10), leftJ(10), leftJInv(10), adj(10);

    for (size_t i = 0; i < omegas.size(); ++i) {
        Eigen::Vector3d omega = omegas[i];
        Eigen::Matrix3d Jr  = Sophus::SO3d::leftJacobian(-omega);
        Eigen::Matrix3d Jl  = Sophus::SO3d::leftJacobian(omega);
        Eigen::Matrix3d Ad  = Sophus::SO3d::exp(omega).Adj();
        rightJ[i]    = Jr;
        rightJInv[i] = Jr.inverse();
        leftJ[i]     = Jl;
        leftJInv[i]  = Jl.inverse();
        adj[i]       = Ad;
    }

    fs::create_directories("data_so3");
    writeResults("data_so3/right_jacobians.csv", omegas, rightJ);
    writeResults("data_so3/right_jacobians_inv.csv", omegas, rightJInv);
    writeResults("data_so3/left_jacobians.csv", omegas, leftJ);
    writeResults("data_so3/left_jacobians_inv.csv", omegas, leftJInv);
    writeResults("data_so3/adjoints.csv", omegas, adj);
}

int main() {
    test_se3();
    test_so3();
}
