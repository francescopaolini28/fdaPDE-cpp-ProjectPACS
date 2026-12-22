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

#ifndef __SPATIAL_REGRESSION_H__
#define __SPATIAL_REGRESSION_H__

#include "./fdaPDE/src/models/header_check.h"

namespace fdapde {

template <typename VariationalSolver>
    requires(std::is_same_v<typename VariationalSolver::solver_category, ls_solver>)
class SRPDE {
   private:
    using solver_t = std::decay_t<VariationalSolver>;
    using vector_t = Eigen::Matrix<double, Dynamic, 1>;
    using matrix_t = Eigen::Matrix<double, Dynamic, Dynamic>;
    using sparse_matrix_t = Eigen::SparseMatrix<double>;
    static constexpr int n_lambda = solver_t::n_lambda;
   public:
    SRPDE() noexcept = default;
    template <typename GeoFrame, typename Penalty>
    SRPDE(const std::string& formula, const GeoFrame& gf, Penalty&& penalty) noexcept :
        solver_(), geo_category_(gf[0].category().begin(), gf[0].category().end()) {
        discretize(penalty.get());
        analyze_data(formula, gf);
    }
    // modifiers
    template <typename... Args> void discretize(Args&&... args) { solver_.discretize(std::forward<Args>(args)...); }
    template <typename GeoFrame, typename WeightMatrix>
    void analyze_data(const std::string& formula, const GeoFrame& gf, const WeightMatrix& W) {
        fdapde_assert(gf.n_layers() == 1);
        Formula formula_(formula);
	n_obs_  = gf[0].rows();
	n_covs_ = 0;
        for (const std::string& token : formula_.rhs()) {
            if (gf.contains(token)) { n_covs_++; }
        }
        solver_.analyze_data(formula, gf, W);
    }
    template <typename GeoFrame> void analyze_data(const std::string& formula, const GeoFrame& gf) {
        analyze_data(formula, gf, vector_t::Ones(gf[0].rows()).asDiagonal());
    }
    // fitting
    template <typename... Args> auto fit(Args&&... args) { return solver_.fit(std::forward<Args>(args)...); }
    // observers
    const vector_t& f() const { return solver_.f(); }
    const vector_t& beta() const { return solver_.beta(); }
    const vector_t& misfit() const { return solver_.misfit(); }
    int n_covs() const { return n_covs_; }
    int n_obs() const { return n_obs_; }


    double edf(int r = 100, int seed = random_seed) {
        return solver_.edf(r, seed);
    }
    double edf_SS(int r = 100, int seed = random_seed) {
        return solver_.edf_SS(r, seed);
    }

    const vector_t& response() const { return solver_.response(); }
    const matrix_t& design_matrix() const { return solver_.design_matrix(); }
    const sparse_matrix_t& weights() const { return solver_.weights(); }
    vector_t fitted() const {
        vector_t fitted_ = solver_.fn();
        if constexpr (requires(solver_t s) { s.design_matrix(); }) {
            if (n_covs_ != 0) { fitted_ += solver_.design_matrix() * beta(); }
        }
        return fitted_;
    }

    struct gcv_t : public ScalarFieldBase<n_lambda, gcv_t> {
        using Base = ScalarFieldBase<1, gcv_t>;
        static constexpr int StaticInputSize = n_lambda;
        static constexpr int NestAsRef = 0;
        static constexpr int XprBits = 0;
        using Scalar = double;
        using InputType = Vector<Scalar, StaticInputSize>;
        using edf_cache_t = std::unordered_map<
        std::array<double, StaticInputSize>, double, internals::std_array_hash<double, StaticInputSize>>;
        
        struct criterion_data {
            double n, q, rss, edf, dor;
        };

        inline double compute_gcv(const criterion_data& d) const{ return (d.n / (d.dor * d.dor)) * d.rss; }


        gcv_t() noexcept = default;

        gcv_t(SRPDE* model) : model_(model), n_(model->n_obs()), q_(model->n_covs()), r_(100), seed_(random_seed) { }
        gcv_t(SRPDE* model, const edf_cache_t& edf_cache) : model_(model),  n_(model->n_obs()), q_(model->n_covs()), edf_cache_(edf_cache), r_(100), seed_(random_seed)  { }    
        gcv_t(SRPDE* model, const edf_cache_t& edf_cache, int r, int seed) : model_(model),  n_(model->n_obs()), q_(model->n_covs()), edf_cache_(edf_cache), r_(r), seed_(seed)   { }
        gcv_t(SRPDE* model, int r, int seed) : model_(model), n_(model->n_obs()), q_(model->n_covs()), r_(r), seed_(seed) { }

        template <typename InputType_>
            requires(internals::is_subscriptable<InputType_, int>)
        constexpr double operator()(const InputType_& lambda) {
            return internals::apply_index_pack<n_lambda>([&]<int... Ns_>() { return operator()(lambda[Ns_]...); });
        }
        template <typename... LambdaT>
            requires(std::is_convertible_v<LambdaT, double> && ...) && (sizeof...(LambdaT) == StaticInputSize)
        constexpr double operator()(LambdaT... lambda) {

            std::array<double, StaticInputSize> lambda_vec {lambda...};

            model_->fit(static_cast<double>(lambda)...);
            
            if (edf_cache_.find(lambda_vec) == edf_cache_.end()) {
                edf_cache_[lambda_vec] = model_->edf(r_, seed_);
            }
            
            double rss = (model_->fitted() - model_->response()).squaredNorm();
            double edf = edf_cache_.at(lambda_vec);
            double dor = n_ - edf;   // residual degrees of freedom, trace of (I - S)
            criterion_data data{ static_cast<double>(n_), static_cast<double>(q_), rss, edf, dor };
            return compute_gcv(data);
        }
        // observers & setters
        const edf_cache_t& edf_cache() const { return edf_cache_; }
        edf_cache_t& edf_cache() { return edf_cache_; }
        private:
        SRPDE* model_;
        int n_ = 0, q_ = 0;
        edf_cache_t edf_cache_;
        int r_, seed_;
    };

    gcv_t gcv() { return gcv_t(this); }
    gcv_t gcv(const typename gcv_t::edf_cache_t& edf_cache) { return gcv_t(this, edf_cache); }
    gcv_t gcv(int r, int seed) { return gcv_t(this, r, seed); }
    gcv_t gcv(const typename gcv_t::edf_cache_t& edf_cache, int r, int seed) { return gcv_t(this, edf_cache, r, seed); }


    struct rcv_t : public ScalarFieldBase<n_lambda, rcv_t> {
        using Base = ScalarFieldBase<1, rcv_t>;
        static constexpr int StaticInputSize = n_lambda;
        static constexpr int NestAsRef = 0;
        static constexpr int XprBits = 0;
        using Scalar = double;
        using InputType = Vector<Scalar, StaticInputSize>;
        using edf_cache_t = std::unordered_map<
        std::array<double, StaticInputSize>, double, internals::std_array_hash<double, StaticInputSize>>;
        
        struct criterion_data {
            double n, q, rss, edf, dor;
        };

        inline double compute_rcv(const criterion_data& d) const{ return (d.rss / d.n) * (1.0 + 1.0 / d.n + ((d.n - d.dor) * (d.n - d.dor))) / ((1.0 + (1.0 / d.n) + (d.n - d.dor)) * (1.0 + (1.0 /d.n) + (d.n - d.dor))); }


        rcv_t() noexcept = default;

        rcv_t(SRPDE* model) : model_(model), n_(model->n_obs()), q_(model->n_covs()), r_(100), seed_(random_seed) { }
        rcv_t(SRPDE* model, const edf_cache_t& edf_cache) : model_(model),  n_(model->n_obs()), q_(model->n_covs()), edf_cache_(edf_cache), r_(100), seed_(random_seed)  { }    
        rcv_t(SRPDE* model, const edf_cache_t& edf_cache, int r, int seed) : model_(model),  n_(model->n_obs()), q_(model->n_covs()), edf_cache_(edf_cache), r_(r), seed_(seed)   { }
        rcv_t(SRPDE* model, int r, int seed) : model_(model), n_(model->n_obs()), q_(model->n_covs()), r_(r), seed_(seed) { }

        template <typename InputType_>
            requires(internals::is_subscriptable<InputType_, int>)
        constexpr double operator()(const InputType_& lambda) {
            return internals::apply_index_pack<n_lambda>([&]<int... Ns_>() { return operator()(lambda[Ns_]...); });
        }
        template <typename... LambdaT>
            requires(std::is_convertible_v<LambdaT, double> && ...) && (sizeof...(LambdaT) == StaticInputSize)
        constexpr double operator()(LambdaT... lambda) {

            std::array<double, StaticInputSize> lambda_vec {lambda...};

            model_->fit(static_cast<double>(lambda)...);
            
            if (edf_cache_.find(lambda_vec) == edf_cache_.end()) {
                edf_cache_[lambda_vec] = model_->edf(r_, seed_);
            }
            
            double rss = (model_->fitted() - model_->response()).squaredNorm();
            double edf = edf_cache_.at(lambda_vec);
            double dor = n_ - edf;   // residual degrees of freedom, trace of (I - S)
            criterion_data data{ static_cast<double>(n_), static_cast<double>(q_), rss, edf, dor };
            return compute_rcv(data);
        }
        // observers & setters
        const edf_cache_t& edf_cache() const { return edf_cache_; }
        edf_cache_t& edf_cache() { return edf_cache_; }
        private:
        SRPDE* model_;
        int n_ = 0, q_ = 0;
        edf_cache_t edf_cache_;
        int r_, seed_;
    };

    rcv_t rcv() { return rcv_t(this); }
    rcv_t rcv(const typename rcv_t::edf_cache_t& edf_cache) { return rcv_t(this, edf_cache); }
    rcv_t rcv(int r, int seed) { return rcv_t(this, r, seed); }
    rcv_t rcv(const typename rcv_t::edf_cache_t& edf_cache, int r, int seed) { return rcv_t(this, edf_cache, r, seed); }


    struct gfaic_t : public ScalarFieldBase<n_lambda, gfaic_t> {
        using Base = ScalarFieldBase<1, gfaic_t>;
        static constexpr int StaticInputSize = n_lambda;
        static constexpr int NestAsRef = 0;
        static constexpr int XprBits = 0;
        using Scalar = double;
        using InputType = Vector<Scalar, StaticInputSize>;
        using edf_cache_t = std::unordered_map<
        std::array<double, StaticInputSize>, double, internals::std_array_hash<double, StaticInputSize>>;
        
        struct criterion_data {
            double n, q, rss, edf, dor;
        };

        inline double compute_gfaic(const criterion_data& d) const{ return (d.rss / d.n) + std::exp(2.0 * (d.n - d.dor) / d.n); }

        gfaic_t() noexcept = default;

        gfaic_t(SRPDE* model) : model_(model), n_(model->n_obs()), q_(model->n_covs()), r_(100), seed_(random_seed) { }
        gfaic_t(SRPDE* model, const edf_cache_t& edf_cache) : model_(model),  n_(model->n_obs()), q_(model->n_covs()), edf_cache_(edf_cache), r_(100), seed_(random_seed)  { }    
        gfaic_t(SRPDE* model, const edf_cache_t& edf_cache, int r, int seed) : model_(model),  n_(model->n_obs()), q_(model->n_covs()), edf_cache_(edf_cache), r_(r), seed_(seed)  { }
        gfaic_t(SRPDE* model, int r, int seed) : model_(model), n_(model->n_obs()), q_(model->n_covs()), r_(r), seed_(seed) { }

        template <typename InputType_>
            requires(internals::is_subscriptable<InputType_, int>)
        constexpr double operator()(const InputType_& lambda) {
            return internals::apply_index_pack<n_lambda>([&]<int... Ns_>() { return operator()(lambda[Ns_]...); });
        }
        template <typename... LambdaT>
            requires(std::is_convertible_v<LambdaT, double> && ...) && (sizeof...(LambdaT) == StaticInputSize)
        constexpr double operator()(LambdaT... lambda) {

            std::array<double, StaticInputSize> lambda_vec {lambda...};

            model_->fit(static_cast<double>(lambda)...);
            
            if (edf_cache_.find(lambda_vec) == edf_cache_.end()) {   // cache Tr[S]
                edf_cache_[lambda_vec] = model_->edf(r_, seed_);
            }
            
            double rss = (model_->fitted() - model_->response()).squaredNorm();
            double edf = edf_cache_.at(lambda_vec);
            double dor = n_ - edf;   // residual degrees of freedom, trace of (I - S)
            criterion_data data{ static_cast<double>(n_), static_cast<double>(q_), rss, edf, dor };
            return compute_gfaic(data);
        }
        // observers & setters
        const edf_cache_t& edf_cache() const { return edf_cache_; }
        edf_cache_t& edf_cache() { return edf_cache_; }
        private:
        SRPDE* model_;
        int n_ = 0, q_ = 0;
        edf_cache_t edf_cache_;
        int r_, seed_;
    };

    gfaic_t gfaic() { return gfaic_t(this); }
    gfaic_t gfaic(const typename gfaic_t::edf_cache_t& edf_cache) { return gfaic_t(this, edf_cache); }
    gfaic_t gfaic(int r, int seed) { return gfaic_t(this, r, seed); }
    gfaic_t gfaic(const typename gfaic_t::edf_cache_t& edf_cache, int r, int seed) { return gfaic_t(this, edf_cache, r, seed); }


    struct improvedaic_t : public ScalarFieldBase<n_lambda, improvedaic_t> {
        using Base = ScalarFieldBase<1, improvedaic_t>;
        static constexpr int StaticInputSize = n_lambda;
        static constexpr int NestAsRef = 0;
        static constexpr int XprBits = 0;
        using Scalar = double;
        using InputType = Vector<Scalar, StaticInputSize>;
        using edf_cache_t = std::unordered_map<
        std::array<double, StaticInputSize>, double, internals::std_array_hash<double, StaticInputSize>>;
        
        struct criterion_data {
            double n, q, rss, edf, dor;
        };

        inline double compute_improvedaic(const criterion_data& d) const{ return std::log(d.rss / d.n) + 1.0 + 2.0 * (1.0 + (d.n - d.dor)) / (d.dor - 2.0); } 

        improvedaic_t() noexcept = default;

        improvedaic_t(SRPDE* model) : model_(model), n_(model->n_obs()), q_(model->n_covs()), r_(100), seed_(random_seed) { }
        improvedaic_t(SRPDE* model, const edf_cache_t& edf_cache) : model_(model),  n_(model->n_obs()), q_(model->n_covs()), edf_cache_(edf_cache), r_(100), seed_(random_seed)  { }    
        improvedaic_t(SRPDE* model, const edf_cache_t& edf_cache, int r, int seed) : model_(model),  n_(model->n_obs()), q_(model->n_covs()), edf_cache_(edf_cache), r_(r), seed_(seed)   { }
        improvedaic_t(SRPDE* model, int r, int seed) : model_(model), n_(model->n_obs()), q_(model->n_covs()), r_(r), seed_(seed) { }

        template <typename InputType_>
            requires(internals::is_subscriptable<InputType_, int>)
        constexpr double operator()(const InputType_& lambda) {
            return internals::apply_index_pack<n_lambda>([&]<int... Ns_>() { return operator()(lambda[Ns_]...); });
        }
        template <typename... LambdaT>
            requires(std::is_convertible_v<LambdaT, double> && ...) && (sizeof...(LambdaT) == StaticInputSize)
        constexpr double operator()(LambdaT... lambda) {

            std::array<double, StaticInputSize> lambda_vec {lambda...};

            model_->fit(static_cast<double>(lambda)...);
            
            if (edf_cache_.find(lambda_vec) == edf_cache_.end()) {   // cache Tr[S]
                edf_cache_[lambda_vec] = model_->edf(r_, seed_);
            }
            
            double rss = (model_->fitted() - model_->response()).squaredNorm();
            double edf = edf_cache_.at(lambda_vec);
            double dor = n_ - edf;   // residual degrees of freedom, trace of (I - S)
            criterion_data data{ static_cast<double>(n_), static_cast<double>(q_), rss, edf, dor };
            return compute_improvedaic(data);
        }
        // observers & setters
        const edf_cache_t& edf_cache() const { return edf_cache_; }
        edf_cache_t& edf_cache() { return edf_cache_; }
        private:
        SRPDE* model_;
        int n_ = 0, q_ = 0;
        edf_cache_t edf_cache_;
        int r_, seed_;
    };

    improvedaic_t improvedaic() { return improvedaic_t(this); }
    improvedaic_t improvedaic(const typename improvedaic_t::edf_cache_t& edf_cache) { return improvedaic_t(this, edf_cache); }
    improvedaic_t improvedaic(int r, int seed) { return improvedaic_t(this, r, seed); }
    improvedaic_t improvedaic(const typename improvedaic_t::edf_cache_t& edf_cache, int r, int seed) { return improvedaic_t(this, edf_cache, r, seed); }

    
    struct cp_t : public ScalarFieldBase<n_lambda, cp_t> {
        using Base = ScalarFieldBase<1, cp_t>;
        static constexpr int StaticInputSize = n_lambda;
        static constexpr int NestAsRef = 0;
        static constexpr int XprBits = 0;
        using Scalar = double;
        using InputType = Vector<Scalar, StaticInputSize>;
        using edf_cache_t = std::unordered_map<
        std::array<double, StaticInputSize>, double, internals::std_array_hash<double, StaticInputSize>>;

        struct criterion_data {
            double n, q, rss, edf, dor, sigma2_hat;
        };

        inline double compute_cp(const criterion_data& d) const{ return 1.0/d.n * (d.rss + 2*d.sigma2_hat*(d.n - d.dor) - d.sigma2_hat); }

        void compute_sigmaHat () {
            fdapde_assert(lambda_grid_.size() > 0);
            double best_lam = lambda_grid_[0];
            double best_rss = std::numeric_limits<double>::max();
            double min_gcv = std::numeric_limits<double>::max();
            for (double lam : lambda_grid_) {
                model_->fit(lam);                
                std::array<double, StaticInputSize> lam_vec{lam};
                double edf;
                if (edf_cache_.find(lam_vec) == edf_cache_.end()) {
                    edf = model_->edf(r_, seed_);
                    edf_cache_[lam_vec] = edf;
                } else {
                    edf = edf_cache_.at(lam_vec);
                }
                double rss = (model_->fitted() - model_->response()).squaredNorm();
                double dor = n_ - edf;
                // gcv is the criterion chosen to select lambda_pilot
                double gcv = (n_ / (dor * dor)) * rss;
                if (gcv < min_gcv) {
                    min_gcv = gcv;
                    best_lam = lam;
                    best_rss = rss;
                }
            }

            model_->fit(best_lam);
            std::array<double, StaticInputSize> best_lam_vec{best_lam};
            double traceS = edf_cache_.at(best_lam_vec);
            sigma2_hat_ = best_rss / (n_ - traceS);
        }
        
        cp_t() noexcept = default;
        cp_t(SRPDE* model, const std::vector<double>& lambda_grid = {1e-4, 1e-3, 1e-2, 0.1, 1.0}) : model_(model), n_(model->n_obs()), q_(model->n_covs()), r_(100), seed_(random_seed), lambda_grid_(lambda_grid) { }
        cp_t(SRPDE* model, const edf_cache_t& edf_cache, const std::vector<double>& lambda_grid = {1e-4, 1e-3, 1e-2, 0.1, 1.0}) : model_(model), n_(model->n_obs()), q_(model->n_covs()), edf_cache_(edf_cache), r_(100), seed_(random_seed), lambda_grid_(lambda_grid) { }     
        cp_t(SRPDE* model, const edf_cache_t& edf_cache, int r, int seed, const std::vector<double>& lambda_grid = {1e-4, 1e-3, 1e-2, 0.1, 1.0}) : model_(model),  n_(model->n_obs()), q_(model->n_covs()), edf_cache_(edf_cache), r_(r), seed_(seed), lambda_grid_(lambda_grid) { }
        cp_t(SRPDE* model, int r, int seed, const std::vector<double>& lambda_grid = {1e-4, 1e-3, 1e-2, 0.1, 1.0}) : model_(model), n_(model->n_obs()), q_(model->n_covs()), r_(r), seed_(seed), lambda_grid_(lambda_grid) { }
            
        template <typename InputType_>
            requires(internals::is_subscriptable<InputType_, int>)
        constexpr double operator()(const InputType_& lambda) {
            return internals::apply_index_pack<n_lambda>([&]<int... Ns_>() { return operator()(lambda[Ns_]...); });
        }
        template <typename... LambdaT>
            requires(std::is_convertible_v<LambdaT, double> && ...) && (sizeof...(LambdaT) == StaticInputSize)
        constexpr double operator()(LambdaT... lambda) {

            std::array<double, StaticInputSize> lambda_vec {lambda...};
            if(!sigma2_hat_.has_value()) { this->compute_sigmaHat(); }
            model_->fit(static_cast<double>(lambda)...);   
            if (edf_cache_.find(lambda_vec) == edf_cache_.end()) {   // cache Tr[S]
                edf_cache_[lambda_vec] = model_->edf(r_, seed_);
            }
            double rss = (model_->fitted() - model_->response()).squaredNorm();
            double edf = edf_cache_.at(lambda_vec);
            double dor = n_ - edf;   // residual degrees of freedom, trace of (I - S)
            double sigma2_hat = 0.0;
            if (sigma2_hat_.has_value()) {
                sigma2_hat = sigma2_hat_.value();
            }
            criterion_data data{ static_cast<double>(n_), static_cast<double>(q_), rss, edf, dor, sigma2_hat};
            return compute_cp(data);
        }
        // observers & setters
        const edf_cache_t& edf_cache() const { return edf_cache_; }
        edf_cache_t& edf_cache() { return edf_cache_; }
    
        private:
        SRPDE* model_;
        int n_ = 0, q_ = 0;
        edf_cache_t edf_cache_;
        int r_, seed_;
        std::vector<double> lambda_grid_;
        std::optional<double> sigma2_hat_ = std::nullopt;
    };

    cp_t cp() { return cp_t(this); }
    cp_t cp(const typename cp_t::edf_cache_t& edf_cache) { return cp_t(this, edf_cache); }
    cp_t cp(int r, int seed) { return cp_t(this, r, seed); }
    cp_t cp(const typename cp_t::edf_cache_t& edf_cache, int r, int seed) { return cp_t(this, edf_cache, r, seed); }
    


    struct pse_t : public ScalarFieldBase<n_lambda, pse_t> {
        using Base = ScalarFieldBase<1, pse_t>;
        static constexpr int StaticInputSize = n_lambda;
        static constexpr int NestAsRef = 0;
        static constexpr int XprBits = 0;
        using Scalar = double;
        using InputType = Vector<Scalar, StaticInputSize>;
        using edf_cache_t = std::unordered_map<
        std::array<double, StaticInputSize>, double, internals::std_array_hash<double, StaticInputSize>>;

        struct criterion_data {
            double n, q, rss, edf, dor, edf_SS, sigma2_hat;
        };

        inline double compute_pse(const criterion_data& d) const { return d.sigma2_hat * (1.0 + d.edf_SS/d.n) + d.rss/d.n; }
        
        void compute_sigmaHat () {
            fdapde_assert(lambda_grid_.size() > 0);
            double best_lam = lambda_grid_[0];
            double best_rss = std::numeric_limits<double>::max();
            double min_gcv = std::numeric_limits<double>::max();
            for (double lam : lambda_grid_) {
                model_->fit(lam);                
                std::array<double, StaticInputSize> lam_vec{lam};
                double edf;
                if (edf_cache_.find(lam_vec) == edf_cache_.end()) {
                    edf = model_->edf(r_, seed_);
                    edf_cache_[lam_vec] = edf;
                } else {
                    edf = edf_cache_.at(lam_vec);
                }
                double rss = (model_->fitted() - model_->response()).squaredNorm();
                double dor = n_ - edf;
                // gcv is the criterion chosen to select lambda_pilot
                double gcv = (n_ / (dor * dor)) * rss;
                if (gcv < min_gcv) {
                    min_gcv = gcv;
                    best_lam = lam;
                    best_rss = rss;
                }
            }
            model_->fit(best_lam);
            std::array<double, StaticInputSize> best_lam_vec{best_lam};
            double traceSS;
            double traceS = edf_cache_.at(best_lam_vec);
            
            if (edf_SS_cache_.find(best_lam_vec) == edf_SS_cache_.end()) {
                traceSS = model_->edf_SS(r_, seed_);
                edf_SS_cache_[best_lam_vec] = traceSS;
            } else {
                traceSS = edf_SS_cache_.at(best_lam_vec);
            }
            sigma2_hat_ = best_rss / (n_ - 2*traceS + traceSS);
        }

        //Constructors
        pse_t() noexcept = default;

        pse_t(SRPDE* model, const std::vector<double>& lambda_grid = {1e-4, 1e-3, 1e-2, 0.1, 1.0}) : model_(model), n_(model->n_obs()), q_(model->n_covs()), r_(100), seed_(random_seed), lambda_grid_(lambda_grid) { }
        pse_t(SRPDE* model, const edf_cache_t& edf_cache, const std::vector<double>& lambda_grid = {1e-4, 1e-3, 1e-2, 0.1, 1.0}) : model_(model), n_(model->n_obs()), q_(model->n_covs()), edf_cache_(edf_cache), r_(100), seed_(random_seed), lambda_grid_(lambda_grid) { }     
        pse_t(SRPDE* model, const edf_cache_t& edf_cache, int r, int seed, const std::vector<double>& lambda_grid = {1e-4, 1e-3, 1e-2, 0.1, 1.0}) : model_(model), n_(model->n_obs()), q_(model->n_covs()), edf_cache_(edf_cache), r_(r), seed_(seed), lambda_grid_(lambda_grid) { }
        pse_t(SRPDE* model, const edf_cache_t& edf_cache, const edf_cache_t& edf_SS_cache, const std::vector<double>& lambda_grid = {1e-4, 1e-3, 1e-2, 0.1, 1.0}) : model_(model), n_(model->n_obs()), q_(model->n_covs()), edf_cache_(edf_cache), edf_SS_cache_(edf_SS_cache), r_(100), seed_(random_seed), lambda_grid_(lambda_grid) { }
        pse_t(SRPDE* model, const edf_cache_t& edf_cache, const edf_cache_t& edf_SS_cache, int r, int seed, const std::vector<double>& lambda_grid = {1e-4, 1e-3, 1e-2, 0.1, 1.0}) : model_(model), n_(model->n_obs()), q_(model->n_covs()), edf_cache_(edf_cache), edf_SS_cache_(edf_SS_cache), r_(r), seed_(seed), lambda_grid_(lambda_grid){ }
        pse_t(SRPDE* model, int r, int seed, const std::vector<double>& lambda_grid = {1e-4, 1e-3, 1e-2, 0.1, 1.0}) : model_(model), n_(model->n_obs()), q_(model->n_covs()), r_(r), seed_(seed), lambda_grid_(lambda_grid) { }

        template <typename InputType_>
            requires(internals::is_subscriptable<InputType_, int>)
        constexpr double operator()(const InputType_& lambda) {
            return internals::apply_index_pack<n_lambda>([&]<int... Ns_>() { return operator()(lambda[Ns_]...); });
        }
        template <typename... LambdaT>
            requires(std::is_convertible_v<LambdaT, double> && ...) && (sizeof...(LambdaT) == StaticInputSize)
        constexpr double operator()(LambdaT... lambda) {

            std::array<double, StaticInputSize> lambda_vec {lambda...};

            if(!sigma2_hat_.has_value()) {
                this->compute_sigmaHat();
            }

            model_->fit(static_cast<double>(lambda)...);
            if (edf_cache_.find(lambda_vec) == edf_cache_.end()) {   // cache Tr[S]
                edf_cache_[lambda_vec] = model_->edf(r_, seed_);
            }
            double edf_SS = 0.0;
            if (edf_SS_cache_.find(lambda_vec) == edf_SS_cache_.end()) {   // cache Tr[S]
                edf_SS_cache_[lambda_vec] = model_->edf_SS(r_, seed_);
            }
            edf_SS = edf_SS_cache_.at(lambda_vec);  
    
            double rss = (model_->fitted() - model_->response()).squaredNorm();
            double edf = edf_cache_.at(lambda_vec);
            double dor = n_ - edf;   // residual degrees of freedom, trace of (I - S)
            double sigma2_hat = 0.0;
            if (sigma2_hat_.has_value()) {
                sigma2_hat = sigma2_hat_.value();
            }
            criterion_data data{ static_cast<double>(n_), static_cast<double>(q_), rss, edf, dor, edf_SS, sigma2_hat };
            return compute_pse(data);
        }
        // observers & setters
        const edf_cache_t& edf_cache() const { return edf_cache_; }
        edf_cache_t& edf_cache() { return edf_cache_; }
        const edf_cache_t& edf_SS_cache() const { return edf_SS_cache_; }
        edf_cache_t& edf_SS_cache() { return edf_SS_cache_; }
    
        private:
        SRPDE* model_;
        int n_ = 0, q_ = 0;
        edf_cache_t edf_cache_;
        edf_cache_t edf_SS_cache_;
        // stochastic edf approximation parameter
        int r_, seed_;      
        std::vector<double> lambda_grid_;   // era vector_t: un vettore Eigen non si costruisce da std::vector
        std::optional<double> sigma2_hat_ = std::nullopt;
    };
    

    pse_t pse() { return pse_t(this); }
    pse_t pse(const typename pse_t::edf_cache_t& edf_cache) { return pse_t(this, edf_cache); }
    pse_t pse(const typename pse_t::edf_cache_t& edf_cache, const typename pse_t::edf_cache_t& edf_SS_cache) { return pse_t(this, edf_cache, edf_SS_cache); }
    pse_t pse(int r, int seed) { return pse_t(this, r, seed); }
    pse_t pse(const typename pse_t::edf_cache_t& edf_cache, int r, int seed) { return pse_t(this, edf_cache, r, seed); }
    pse_t pse(const typename pse_t::edf_cache_t& edf_cache, const typename pse_t::edf_cache_t& edf_SS_cache, int r, int seed) { return pse_t(this, edf_cache, edf_SS_cache, r, seed); }


    struct cv_t : public ScalarFieldBase<n_lambda, cv_t> {
        using Base = ScalarFieldBase<n_lambda, cv_t>;
        static constexpr int StaticInputSize = n_lambda;
        static constexpr int NestAsRef = 0;
        static constexpr int XprBits = 0;
        using Scalar = double;
        using InputType = Vector<Scalar, StaticInputSize>;

        // Constructors
        cv_t() noexcept = default;

        cv_t(SRPDE* model, const matrix_t& locs, int k = 5, int seed = random_seed, bool block = false,
             double buffer = -1.0)
            : model_(model), locs_(locs),
              seed_(seed == random_seed ? static_cast<int>(std::random_device()()) : seed),
              n_(static_cast<int>(locs.rows())) {
            fdapde_assert(model_ != nullptr && n_ == static_cast<int>(model_->response().rows()));
            y_ = model_->response();   // dati completi, salvati una volta
            q_ = model_->n_covs();
            if (q_ > 0) { Xcov_ = model_->design_matrix(); }
            if (block) {
                fdapde_assert(locs_.cols() >= 2 && k >= 2 && k * k <= n_);
                k_block_split(k, buffer);   
            } else {
                fdapde_assert(k >= 2 && k <= n_);   
                k_ = k;
                k_fold_split();
            }
        }

        void k_fold_split() {
            folds_.clear();
            folds_.reserve(k_);
            std::vector<int> indices(n_);
            std::iota(indices.begin(), indices.end(), 0);
            std::mt19937 rng(seed_);
            std::shuffle(indices.begin(), indices.end(), rng);
            int base_split_obs = n_ / k_;
            int remainder = n_ % k_;

            int current_offset = 0;
            for (int i = 0; i < k_; i++) {
                int current_fold_size = base_split_obs + (i < remainder ? 1 : 0);   // first folds get one more
                folds_.emplace_back(indices.begin() + current_offset,
                                    indices.begin() + current_offset + current_fold_size);
                current_offset += current_fold_size;
            }
        }

        void k_block_split(const int& grid, const double& buffer) {

            //  ______
            // |    |    |    |
            // |6|_7|_8_|
            // |    |    |    |
            // |3|_4|_5_|
            // |    |    |    |
            // |0|_1|_2_|
            //


            fdapde_assert(buffer < 1.0);   // buffer < 0 = nessun buffer (prima era sempre falso)

            
            const double x0 = locs_.col(0).minCoeff(), y0 = locs_.col(1).minCoeff();
            const double dx = std::max(locs_.col(0).maxCoeff() - x0, std::numeric_limits<double>::min());
            const double dy = std::max(locs_.col(1).maxCoeff() - y0, std::numeric_limits<double>::min());

            std::vector<std::vector<int>> cells(grid * grid);
            for (int i = 0; i < n_; ++i) {
                int cx = std::min(static_cast<int>((locs_(i, 0) - x0) / dx * grid), grid - 1);
                int cy = std::min(static_cast<int>((locs_(i, 1) - y0) / dy * grid), grid - 1);
                cells[cy * grid + cx].push_back(i);
            }
            folds_.clear();
            for (auto& c : cells) {
                if (!c.empty()) folds_.push_back(std::move(c));   // empty cells are not folds
            }
            fdapde_assert(folds_.size() >= 2);   // otherwise the training set would be empty
            k_ = static_cast<int>(folds_.size());

            // TODO buffer: remove from each training set the observations closer than buffer to the validation block
        }

        double mse(const vector_t& x, const vector_t& y) const { return (x - y).squaredNorm() / x.size(); }

        // carica nel solver locazioni, risposta e (se ci sono) covariate
        void load_(const matrix_t& locs, const matrix_t& y, const matrix_t& X) {
            if (q_ > 0) { model_->solver_.analyze_data(locs, y, X, vector_t::Ones(locs.rows()).asDiagonal()); }
            else        { model_->solver_.analyze_data(locs, y, vector_t::Ones(locs.rows()).asDiagonal()); }
        }

        template <typename InputType_>
            requires(internals::is_subscriptable<InputType_, int>)
        double operator()(const InputType_& lambda) {
            return internals::apply_index_pack<n_lambda>([&]<int... Ns_>() { return operator()(lambda[Ns_]...); });
        }
        template <typename... LambdaT>
            requires(std::is_convertible_v<LambdaT, double> && ...) && (sizeof...(LambdaT) == StaticInputSize)
        double operator()(LambdaT... lambda) {
            std::array<double, StaticInputSize> lambda_vec {static_cast<double>(lambda)...};
            if (auto it = mse_cache_.find(lambda_vec); it != mse_cache_.end()) return it->second;
            const double lam = lambda_vec[0];

            const matrix_t& X_all = locs_;
            const matrix_t& y_all = y_;   // era model_->response(): dopo il primo lambda conteneva solo un fold
            const int n = n_;
            const Eigen::Index d = X_all.cols();

            double weighted_mse = 0.0;
            std::size_t total_val = 0;

            for (std::size_t f = 0; f < folds_.size(); ++f) {
                const std::vector<int>& val = folds_[f];
                std::vector<bool> is_val(n, false);
                for (int idx : val) is_val[idx] = true;
                std::vector<int> train;
                train.reserve(n - val.size());
                for (int i = 0; i < n; ++i) {
                    if (!is_val[i]) train.push_back(i);
                }

                // populating training and validation sets
                matrix_t X_train(train.size(), d), X_val(val.size(), d);
                matrix_t y_train(train.size(), 1), y_val(val.size(), 1);
                matrix_t W_train(train.size(), q_), W_val(val.size(), q_);   // covariate
                for (std::size_t i = 0; i < train.size(); ++i) {
                    X_train.row(i) = X_all.row(train[i]);
                    y_train(i, 0) = y_all(train[i], 0);
                    if (q_ > 0) W_train.row(i) = Xcov_.row(train[i]);
                }
                for (std::size_t i = 0; i < val.size(); ++i) {
                    X_val.row(i) = X_all.row(val[i]);
                    y_val(i, 0) = y_all(val[i], 0);
                    if (q_ > 0) W_val.row(i) = Xcov_.row(val[i]);
                }

                load_(X_train, y_train, W_train);
                model_->fit(lam);
                vector_t y_hat = model_->solver_.eval_basis_at(X_val) * model_->solver_.f();
                if (q_ > 0) y_hat += W_val * model_->solver_.beta();   // previsione = campo + W beta

                weighted_mse += static_cast<double>(val.size()) * mse(y_hat, y_val.col(0));   // pooled over all obs
                total_val += val.size();
            }
            load_(locs_, y_, Xcov_);   // il modello torna con tutti i dati
            const double score = weighted_mse / static_cast<double>(total_val);   // total_val == n, folds partition (without buffer)
            mse_cache_[lambda_vec] = score;
            return score;
        }
       private:
        using mse_cache_t =
          std::unordered_map<std::array<double, StaticInputSize>, double,
                             internals::std_array_hash<double, StaticInputSize>>;
        SRPDE* model_ = nullptr;
        matrix_t locs_;
        matrix_t y_, Xcov_;   // risposta e covariate complete
        int q_ = 0;           // numero di covariate
        int k_ = 5, seed_ = 0, n_ = 0;
        std::vector<std::vector<int>> folds_;
        mse_cache_t mse_cache_;
    };

    cv_t cv(const matrix_t& locs, int k = 5, int seed = random_seed) { return cv_t(this, locs, k, seed, false); }
    cv_t block_cv(const matrix_t& locs, int grid = 4, double buffer = -1.0, int seed = random_seed) {
        return cv_t(this, locs, grid, seed, true, buffer);
    }

    // Fellner-Schall per la REML (Wood & Fasiolo 2017; slide Panzeri), in notazione Arnone:
    struct fs_reml_t {
        fs_reml_t() noexcept = default;
        fs_reml_t(SRPDE* model, int r = 100, int seed = random_seed, double tol = 1e-6, int max_it = 50,
                  double lambda_max = 1e2) :
            model_(model), r_(r), seed_(seed), tol_(tol), max_it_(max_it), lambda_max_(lambda_max) { }

        std::pair<double, double> compute_fs_REML(double lambda0) const {
            SRPDE& model = *model_;                    
            Eigen::VectorXd z = model.response();      // z
            double lambda = lambda0;

            for (int i = 0; i < max_it_; ++i) {
                model.fit(lambda);
                Eigen::VectorXd zhat = model.fitted();                               // ẑ = Wβ̂ + Ψf̂
                double rss = (zhat - z).squaredNorm();                               // ‖ẑ − z‖²
                Eigen::VectorXd fn = zhat;
                if (model.n_covs() > 0) fn -= model.design_matrix() * model.beta();  // tolgo Wβ̂: fn = Ψf̂
                double ftPf = fn.dot(z - zhat) / lambda;                             // f̂ᵀPf̂

                double edf = model.edf(r_, seed_);                                   // tr S
                double dor = model.n_obs() - edf;                   // n − q − tr S
                if (dor <= 0.0) { lambda = std::min(10.0 * lambda, lambda_max_); continue; }
                double sigma2_hat = rss / dor;

                if (!(ftPf > 0.0) || edf - model.n_covs() - 1.0 <= 0.0) { lambda = lambda_max_; break; }   // numero non valido
                double lambda_new = std::min(sigma2_hat * (edf - model.n_covs() - 1.0) / ftPf, lambda_max_);
                if (std::abs(std::log(lambda_new) - std::log(lambda)) < tol_) { lambda = lambda_new; break; }
                lambda = lambda_new;
            }

            model.fit(lambda);                                                       // fit col lambda finale
            double rss = (model.fitted() - z).squaredNorm();
            double edf = model.edf(r_, seed_);
            double dor = model.n_obs() - edf;
            return std::make_pair(lambda, rss / dor);
        }
       private:
        SRPDE* model_ = nullptr;
        int r_ = 100, seed_ = random_seed;
        double tol_ = 1e-6;
        int max_it_ = 50;
        double lambda_max_ = 1e2;
    };

    fs_reml_t fs_reml() { return fs_reml_t(this); }
    fs_reml_t fs_reml(int r, int seed) { return fs_reml_t(this, r, seed); }
    fs_reml_t fs_reml(int r, int seed, double tol, int max_it, double lambda_max) {
        return fs_reml_t(this, r, seed, tol, max_it, lambda_max);
    }


       


    // inference
    class wald_t {
        using matrix_t = Eigen::Matrix<double, Dynamic, Dynamic>;
        using vector_t = Eigen::Matrix<double, Dynamic, 1>;
        using sparse_matrix_t = Eigen::SparseMatrix<double>;

        // compute model's variance-covariance matrix for the parametric component
        void compute_Vbeta_() const {
            const matrix_t& X = m_->design_matrix();
            const sparse_matrix_t& W = m_->weights();

            matrix_t invSigma = XtWX_.inverse();
            matrix_t H = X * invSigma * X.transpose() * W;

            matrix_t e = (invSigma * X.transpose() * W * S_).transpose();
            Eigen::SparseLU<sparse_matrix_t> invW(W);
            Vbeta_ = sigma_squared_ * (invSigma + e.transpose() * invW.solve(e));
	    return;
        }
        template <typename Distribution>
        std::pair<vector_t, vector_t> confint_beta_(double alpha, const matrix_t& C, Distribution&& distr) const {
            fdapde_assert(C.cols() == q_);
            if (!Vbeta_.has_value()) { compute_Vbeta_(); }
            int p = C.rows();
            double q = distr.quantile(alpha);
            vector_t a = C * m_->beta();
            vector_t b(p);
            for (int i = 0; i < p; ++i) { b[i] = std::sqrt(q * (C.row(i) * (*Vbeta_) * C.row(i).transpose()).value()); }
            // build confidence interval
            return std::make_pair(a - b, a + b);
        }
        // compute model's variance-covariance matrix for the non-parametric component      
        void compute_Vf_() const {
            const auto& s = m_->solver_;
            matrix_t e = invT_ * s.PsiNA().transpose();
            Vf_ = sigma_squared_ * e * Q_ * e.transpose();
	    return;
        }
        template <typename Distribution>
        std::pair<vector_t, vector_t> confint_f_(double alpha, const sparse_matrix_t& Psi, Distribution&& distr) const {
            const auto& s = m_->solver_;
            fdapde_assert(Psi.rows() > 0 && Psi.cols() == s.n_dofs());
            if (!Vf_.has_value()) { compute_Vf_(); }
	    sparse_matrix_t Vf__ = Psi * (*Vf_) * Psi.transpose();
	    double q = distr.quantile(alpha);
	    vector_t a = Psi * s.f();
	    vector_t b = q * (Vf__.diagonal().array()).sqrt();
            // build confidence interval
            return std::make_pair(a - b, a + b);    
        }
       public:
        wald_t() noexcept = default;
        wald_t(const SRPDE* m, bool approx) : m_(m), q_(m->n_covs()) {
            const auto& s = m_->solver_;
            const matrix_t& X = m_->design_matrix();
            const sparse_matrix_t& W = m_->weights();
            XtWX_ = X.transpose() * W * X;

            if (approx) {
                sparse_matrix_t E =
                  s.PsiNA().transpose() * W * s.PsiNA() + s.P(s.lambda(), FSPAI(s.mass()));
                FSPAI invE(E);   // compute approximate inverse
                int n_dofs = s.n_dofs();

                invT_ = woodbury_system_solve(
                  invE, s.U().topRows(n_dofs), -XtWX_, s.V().leftCols(n_dofs), matrix_t::Identity(n_dofs, n_dofs));
            } else {
                matrix_t E = s.PsiNA().transpose() * W * s.PsiNA() + s.P(s.lambda());
                Eigen::PartialPivLU<matrix_t> invE(E);
                int n_dofs = s.n_dofs();

                invT_ = woodbury_system_solve(
                  invE, s.U().topRows(n_dofs), -XtWX_, s.V().leftCols(n_dofs), matrix_t::Identity(n_dofs, n_dofs));
            }
            Q_ = s.Q();   // request matrix Q = W(I - H)
            S_ = s.PsiNA() * invT_ * s.PsiNA().transpose() * Q_;

            // compute variance estimator \sigma^2
            vector_t eps = s.response() - m_->fitted();
            sigma_squared_ = (eps.transpose() * W * eps).value() / (m_->n_obs() - q_ - S_.trace());
        }

        // parametric confidence intervals
        // simultaneous
        std::pair<vector_t, vector_t> confint_sim_beta(double alpha, const matrix_t& C) const {
            return confint_beta_(1 - alpha, C, chi_squared_distribution(C.rows()));
        }
        auto confint_sim_beta(double alpha) const { return confint_sim_beta(alpha, matrix_t::Identity(q_, q_)); }
        // bonferroni corrected
        std::pair<vector_t, vector_t> confint_bon_beta(double alpha, const matrix_t& C) const {
            return confint_beta_(1 - alpha, C, normal_distribution(1 - alpha / (2 * C.rows())));
        }
        auto confint_bon_beta(double alpha) const { return confint_bon_beta(alpha, matrix_t::Identity(q_, q_)); }
        // one-at-a-time
        std::pair<vector_t, vector_t> confint_oat_beta(double alpha, const matrix_t& C) const {
            return confint_beta_(1 - alpha, C, normal_distribution(1 - alpha / 2));
        }
        auto confint_oat_beta(double alpha) const { return confint_oat_beta(alpha, matrix_t::Identity(q_, q_)); }
        // parametric testing
        // simultaneous
        template <typename BetaT>
            requires(internals::is_vector_like_v<BetaT>)
        double test_sim_beta(const BetaT& beta0, const matrix_t& C) const {
            fdapde_assert(beta0.size() == q_);
            if (!Vbeta_.has_value()) { compute_Vbeta_(); }
            vector_t beta0_(q_);
            for (int i = 0; i < q_; ++i) { beta0_[i] = beta0[i]; }
            matrix_t Sigma = C * (*Vbeta_) * C.transpose();
            Eigen::PartialPivLU<matrix_t> invSigma(Sigma);
            double stat = ((C * m_->beta() - beta0_).transpose() * invSigma.solve(C * m_->beta() - beta0_)).value();
            return 1.0 - chi_squared_distribution(q_).cdf(stat);   // return p-value
        }
        template <typename BetaT> double test_sim_beta(const BetaT& beta0) const {
            return test_sim_beta(beta0, matrix_t::Identity(q_, q_));
        }
        double test_sim_beta(const std::initializer_list<double>& beta0, const matrix_t& C) const {
	  return test_sim_beta(std::vector<double> {beta0.begin(), beta0.end()}, C);
        }
        double test_sim_beta(const std::initializer_list<double>& beta0) const {
            return test_sim_beta(std::vector<double> {beta0.begin(), beta0.end()}, matrix_t::Identity(q_, q_));
        }
        // one-at-a-time
        template <typename BetaT>
            requires(internals::is_vector_like_v<BetaT>)
        vector_t test_oat_beta(const BetaT& beta0, const matrix_t& C) const {
            fdapde_assert(beta0.size() == q_);
            if (!Vbeta_.has_value()) { compute_Vbeta_(); }
            vector_t pvalue(q_);
            for (int i = 0; i < q_; ++i) {
                double sigma = (C.row(i) * (*Vbeta_) * C.col(i)).value();
                double stat = (C.row(i).dot(m_->beta()) - beta0[i]) / std::sqrt(sigma);
                pvalue[i] = 2 * normal_distribution(0, 1).cdf(-std::abs(stat));   // compute p-value
            }
            return pvalue;
        }
        template <typename BetaT> vector_t test_oat_beta(const BetaT& beta0) const {
            return test_oat_beta(beta0, matrix_t::Identity(q_, q_));
        }
        vector_t test_oat_beta(const std::initializer_list<double>& beta0, const matrix_t& C) const {
            return test_oat_beta(std::vector<double> {beta0.begin(), beta0.end()}, C);
        }
        vector_t test_oat_beta(const std::initializer_list<double>& beta0) const {
            return test_oat_beta(std::vector<double> {beta0.begin(), beta0.end()}, matrix_t::Identity(q_, q_));
        }

        // non-parametric confidence interval
        template <typename... DataLocs>
        std::pair<vector_t, vector_t> confint_oat_f(double alpha, const DataLocs&... locs) const {
            fdapde_assert(
		std::all_of(m_->geo_category_.begin() FDAPDE_COMMA m_->geo_category_.end() FDAPDE_COMMA
		    [&](auto t) { return t == ltype::point; })
	    );

	    // eval_basis_at must be made public
	    // what if more than one layer and just one matrix of joint space-time points?
	    // what in case of parabolic penalty?
	    
            sparse_matrix_t Psi_p = m_->solver_.eval_basis_at(locs...);

	    
	    
	    return confint_f_(1 - alpha, Psi_p, normal_distribution(1 - alpha / 2));
        }
        auto confint_oat_f(double alpha) const { return confint_f_(alpha, m_->solver_.PsiNA()); }

        // non-parametric testing
        double test_sim_f(const vector_t& f0, const sparse_matrix_t& Psi, double tol = 1e-4) const {
            const auto& s = m_->solver_;
            fdapde_assert(f0.rows() == Psi.rows() && Psi.cols() == s.n_dofs());
            // compute pseudoinverse of matrix Vf_
            if (!Vf_.has_value()) { compute_Vf_(); }
            if (!invVf_.has_value()) {   // compute Vf pseudoinverse
                Eigen::SelfAdjointEigenSolver<matrix_t> eigenVf(Vf_);
                // discard eigenvalues smaller than tol (search first eigenvalues greater than tol)
                vector_t eigval = eigenVf.eigenvalues();
                int i = 0, n = eigval.size();
                for (; i < n && eigval[i] > tol; ++i);
                // build (rank r) pseudoinverse as V_r * D_r^{-1} * V_r^\top (V_r: eigenvectors, D_r: eigenvalues)
                r_ = n - i + 1;
                vector_t inv_eigval = eigval.tail(r_).array().inverse();
                auto eigvec = eigenVf.eigenvectors().rightCols(r_);
                invVf_ = eigvec * inv_eigval.asDiagonal() * eigvec.transpose();
            }
            vector_t fn = Psi * s.f();
            double stat = (fn - f0).transpose() * (*invVf_) * (fn - f0);
            return 1.0 - chi_squared_distribution(r_).cdf(stat);
        }
        double test_sim_f(const vector_t& f0, double tol = 1e-4) const {
            return test_oat_f(f0, m_->solver_.PsiNA(), tol);
        }
       private:
        matrix_t invT_;   // n_dofs x n_dofs matrix (\Psi^\top * Q * \Psi + P_{\lambda})^{-1}
        mutable std::optional<matrix_t> Vbeta_;
        // non-parametric testing
        mutable std::optional<matrix_t> Vf_;
        mutable std::optional<matrix_t> invVf_;
        mutable int r_;   // rank of pseudoinverse

        const SRPDE* m_;
        int q_;

      
        matrix_t XtWX_;   // q x q matrix X^\top * W * X
        double sigma_squared_;
        matrix_t Q_;
        matrix_t S_;

        // if we estimate the trace of S stochastically, and use lmbQ, we never need to assemble and store S_ nor Q_
    };
    wald_t wald(bool approx = true) const { return wald_t(this, approx); }

    class speckman_t { };
   private:
    solver_t solver_;
    int n_obs_ = 0, n_covs_ = 0;
    std::vector<ltype> geo_category_;
};

// deduction guide
template <typename GeoFrame, typename Penalty>
SRPDE(const std::string& formula, const GeoFrame& gf, Penalty&& solver)
  -> SRPDE<typename std::decay_t<Penalty>::solver_t>;

}   // namespace fdapde

#endif //  __SPATIAL_REGRESSION_H__
