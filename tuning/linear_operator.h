// This file is part of fdaPDE, a C++ library for physics-informed
// spatial and functional data analysis.
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <http://www.gnu.org/licenses/>.

#ifndef __LINEAR_OPERATOR_H__
#define __LINEAR_OPERATOR_H__

#include <cassert>
#include <concepts>
#include <utility>
#include <Eigen/Dense>

namespace fdapde {
namespace internals {

using matrix_t = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>;
using vector_t = Eigen::Matrix<double, Eigen::Dynamic, 1>;

// Contract definition.
template <typename T>
concept LinearOperator = requires(const T& op, const vector_t& v, const matrix_t& M) {
    { op.rows() } -> std::convertible_to<Eigen::Index>;
    { op.cols() } -> std::convertible_to<Eigen::Index>;
    { op.size() } -> std::convertible_to<Eigen::Index>;
    { op.apply(v) } -> std::convertible_to<matrix_t>; // apply() always returns a (n x 1) matrix_t
    { op.apply(M) } -> std::convertible_to<matrix_t>;
};

// Transponibility
template <typename T>
concept TransposableOperator = LinearOperator<T>
  && requires(const T& op, const vector_t& v, const matrix_t& M) {
      { op.apply_transpose(v) } -> std::convertible_to<matrix_t>;
      { op.apply_transpose(M) } -> std::convertible_to<matrix_t>;
  };

// A * B
template <LinearOperator A, LinearOperator B>
class ProductOp {
    A a_; B b_;
   public:
    ProductOp(A a, B b) : a_(std::move(a)), b_(std::move(b)) {
        assert(a_.cols() == b_.rows() && "ProductOp: dimension mismatch");
    }
    Eigen::Index rows() const { return a_.rows(); }
    Eigen::Index cols() const { return b_.cols(); }
    Eigen::Index size() const { return rows() * cols(); }
    template <typename X> matrix_t apply(X&& x) const {
        return a_.apply(b_.apply(std::forward<X>(x)));
    }
    template <typename X> requires (TransposableOperator<A> && TransposableOperator<B>)
    matrix_t apply_transpose(X&& x) const {
        return b_.apply_transpose(a_.apply_transpose(std::forward<X>(x)));
    }
};

// A^T
template <TransposableOperator A>
class TransposeOp {
    A a_;
   public:
    explicit TransposeOp(A a) : a_(std::move(a)) { }
    Eigen::Index rows() const { return a_.cols(); }
    Eigen::Index cols() const { return a_.rows(); }
    Eigen::Index size() const { return rows() * cols(); }
    template <typename X> matrix_t apply(X&& x) const {
        return a_.apply_transpose(std::forward<X>(x));
    }
    template <typename X> matrix_t apply_transpose(X&& x) const {
        return a_.apply(std::forward<X>(x));
    }
};

// factories
template <TransposableOperator A>
TransposeOp<A> transpose(A a) {
    return TransposeOp<A>(std::move(a));
}

template <LinearOperator A, LinearOperator B>
ProductOp<A, B> operator*(A a, B b) {
    return ProductOp<A, B>(std::move(a), std::move(b));
}

}   // namespace internals
}   // namespace fdapde

#endif // __LINEAR_OPERATOR_H__