#include <Eigen/Dense>
#include <iostream>
#include <manif/SE2.h>

int main() {
  Eigen::Vector3d tangent_vector_data(1.0, 1.0, 1.0);

  manif::SE2d::Tangent tangent_element(tangent_vector_data);

  std::cout << "Tangent vector :" << std::endl;
  std::cout << tangent_element.coeffs().transpose() << std::endl << std::endl;

  manif::SE2d se2_element = tangent_element.exp();

  Eigen::Matrix3d adjoint_matrix = se2_element.adj();
  Eigen::Matrix3d rj = tangent_element.rjac();
  Eigen::Matrix3d lj = tangent_element.ljac();
  Eigen::Matrix3d rji = tangent_element.rjacinv();
  Eigen::Matrix3d lji = tangent_element.ljacinv();

  std::cout << "X:" << std::endl;
  std::cout << tangent_element.exp().transform() << std::endl;

  std::cout << "Adjoint matrix of X:" << std::endl;
  std::cout << adjoint_matrix << std::endl;

  std::cout << "Right jac matrix of X:" << std::endl;
  std::cout << rj << std::endl;

  std::cout << "Left jac matrix of X:" << std::endl;
  std::cout << lj << std::endl;

  std::cout << "Right jac inv matrix of X:" << std::endl;
  std::cout << rji << std::endl;

  std::cout << "Left jac inv matrix of X:" << std::endl;
  std::cout << lji << std::endl;
}
