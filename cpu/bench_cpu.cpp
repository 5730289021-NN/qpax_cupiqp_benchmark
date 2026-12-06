// Time PIQP (dense), quadprog and eigen-qld on the shared problem bank, one core.
//
//   bench_cpu <problems.bin> <solver> <repeats> <out.bin> <batch>...
//
// <problems.bin> is written by bench/run_cpu_solvers.py: int32 header
// (B, n, m_eq, p_ineq), then Q, q, A, b, G, h as row-major float64 for all B
// problems. The QP is
//
//     min 1/2 x'Qx + q'x   s.t.  A x = b,  G x <= h.
//
// For each batch size the whole batch is solved one problem after another
// (one core, no threads), REPEATS times after one warm-up pass, and the wall
// time of each pass is printed. Per problem, the timed work is everything
// needed to solve a fresh problem: copying/casting its data into the solver
// and solving. Allocation (PIQP setup(), quadprog/QLD workspaces) happens once
// before timing, like qpax's jit compile and cuPIQP's setup().
//
// Solvers: piqp_f64, piqp_f64tol5, piqp_f32, piqp_f32tol5, quadprog, qld.
//
// Then single-problem latency: every problem of the largest batch is solved
// once more and timed on its own (one warm-up pass over them first).
//
// <out.bin> receives, for the largest batch: x (B x n float64), status
// (B int32, 1 = solved), iterations (B int32, -1 if not reported), and the
// single-problem times (B float64, microseconds).

#include <piqp/piqp.hpp>
#include <eigen-qld/QLD.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

extern "C" int qpgen2_(double* G, double* av, int n, double* xv, double* lagr, double* obj,
                       double* C, double* bv, int q, int meq, int* iact, int* nact, int* iter,
                       double* work, int factorized);

using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

struct Bank {
    int B, n, m, p;
    std::vector<double> Q, q, A, b, G, h;
    const double* Qi(int i) const { return Q.data() + size_t(i) * n * n; }
    const double* qi(int i) const { return q.data() + size_t(i) * n; }
    const double* Ai(int i) const { return A.data() + size_t(i) * m * n; }
    const double* bi(int i) const { return b.data() + size_t(i) * m; }
    const double* Gi(int i) const { return G.data() + size_t(i) * p * n; }
    const double* hi(int i) const { return h.data() + size_t(i) * p; }
};

static Bank load(const char* path)
{
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path); std::exit(1); }
    int32_t hdr[4];
    f.read(reinterpret_cast<char*>(hdr), sizeof hdr);
    Bank k{hdr[0], hdr[1], hdr[2], hdr[3], {}, {}, {}, {}, {}, {}};
    auto rd = [&](std::vector<double>& v, size_t count) {
        v.resize(count);
        f.read(reinterpret_cast<char*>(v.data()), count * sizeof(double));
    };
    rd(k.Q, size_t(k.B) * k.n * k.n);
    rd(k.q, size_t(k.B) * k.n);
    rd(k.A, size_t(k.B) * k.m * k.n);
    rd(k.b, size_t(k.B) * k.m);
    rd(k.G, size_t(k.B) * k.p * k.n);
    rd(k.h, size_t(k.B) * k.p);
    if (!f) { std::fprintf(stderr, "short read on %s\n", path); std::exit(1); }
    return k;
}

// One solver instance, reused for every problem. solve(i) solves problem i and
// stores its x, status and iteration count.
struct Runner {
    virtual ~Runner() = default;
    virtual void solve(int i) = 0;
    std::vector<double> x;  // B x n
    std::vector<int32_t> status, iters;
};

template<typename T>
struct PiqpRunner : Runner {
    using Mat = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
    using Vec = Eigen::Matrix<T, Eigen::Dynamic, 1>;
    const Bank& k;
    piqp::DenseSolver<T> s;
    Mat P, A, G;
    Vec c, b, h;

    PiqpRunner(const Bank& bank, T eps) : k(bank)
    {
        x.assign(size_t(k.B) * k.n, 0.0);
        status.assign(k.B, 0);
        iters.assign(k.B, -1);
        load_data(0);
        auto& st = s.settings();
        st.max_iter = 100;  // same cap as the other runs in this repo
        if (eps > 0) {
            st.eps_abs = st.eps_rel = eps;
            st.eps_duality_gap_abs = st.eps_duality_gap_rel = eps;
        }
        if (k.m) s.setup(P, c, A, b, G, piqp::nullopt, h);
        else s.setup(P, c, piqp::nullopt, piqp::nullopt, G, piqp::nullopt, h);
    }

    void load_data(int i)
    {
        P = Eigen::Map<const RowMat>(k.Qi(i), k.n, k.n).cast<T>();
        c = Eigen::Map<const Eigen::VectorXd>(k.qi(i), k.n).cast<T>();
        A = Eigen::Map<const RowMat>(k.Ai(i), k.m, k.n).cast<T>();
        b = Eigen::Map<const Eigen::VectorXd>(k.bi(i), k.m).cast<T>();
        G = Eigen::Map<const RowMat>(k.Gi(i), k.p, k.n).cast<T>();
        h = Eigen::Map<const Eigen::VectorXd>(k.hi(i), k.p).cast<T>();
    }

    void solve(int i) override
    {
        load_data(i);
        if (k.m) s.update(P, c, A, b, G, piqp::nullopt, h);
        else s.update(P, c, piqp::nullopt, piqp::nullopt, G, piqp::nullopt, h);
        piqp::Status st = s.solve();
        const auto& r = s.result();
        for (int j = 0; j < k.n; ++j) x[size_t(i) * k.n + j] = double(r.x(j));
        status[i] = st == piqp::PIQP_SOLVED ? 1 : int(st);
        iters[i] = int(r.info.iter);
    }
};

// quadprog: min 1/2 x'Gx - a'x  s.t.  C'x >= b (first meq rows equalities).
// C is n x (m + p), column-major, so constraint j is n contiguous doubles:
// rows of A, then rows of -G. bv = [b; -h], a = -q.
struct QuadprogRunner : Runner {
    const Bank& k;
    int nc;
    std::vector<double> Gw, av, C, bv, lagr, work;
    std::vector<int> iact;

    explicit QuadprogRunner(const Bank& bank) : k(bank), nc(bank.m + bank.p)
    {
        x.assign(size_t(k.B) * k.n, 0.0);
        status.assign(k.B, 0);
        iters.assign(k.B, -1);
        int r = std::min(k.n, nc);
        Gw.resize(size_t(k.n) * k.n);
        av.resize(k.n);
        C.resize(size_t(k.n) * nc);
        bv.resize(nc);
        lagr.resize(nc);
        iact.resize(nc);
        work.resize(2 * k.n + 2 * nc + r * (r + 5) / 2);
    }

    void solve(int i) override
    {
        std::memcpy(Gw.data(), k.Qi(i), sizeof(double) * k.n * k.n);  // Q symmetric
        for (int j = 0; j < k.n; ++j) av[j] = -k.qi(i)[j];
        std::memcpy(C.data(), k.Ai(i), sizeof(double) * k.m * k.n);
        const double* G = k.Gi(i);
        double* Cg = C.data() + size_t(k.m) * k.n;
        for (int j = 0; j < k.p * k.n; ++j) Cg[j] = -G[j];
        std::memcpy(bv.data(), k.bi(i), sizeof(double) * k.m);
        for (int j = 0; j < k.p; ++j) bv[k.m + j] = -k.hi(i)[j];
        std::fill(work.begin(), work.end(), 0.0);
        double obj = 0;
        int nact = 0, it[2] = {0, 0};
        int ret = qpgen2_(Gw.data(), av.data(), k.n, x.data() + size_t(i) * k.n, lagr.data(),
                          &obj, C.data(), bv.data(), nc, k.m, iact.data(), &nact, it,
                          work.data(), 0);
        status[i] = ret == 0 ? 1 : -ret;
        iters[i] = it[0];
    }
};

// eigen-qld: min 1/2 x'Qx + c'x  s.t.  Aeq x = beq,  Aineq x <= bineq,  xl <= x <= xu.
// No variable bounds in these problems, so xl/xu are +-1e20.
struct QldRunner : Runner {
    const Bank& k;
    Eigen::QLD qld;
    Eigen::MatrixXd Q, Aeq, Ain;
    Eigen::VectorXd c, beq, bin, xl, xu;

    explicit QldRunner(const Bank& bank) : k(bank), qld(bank.n, bank.m, bank.p)
    {
        x.assign(size_t(k.B) * k.n, 0.0);
        status.assign(k.B, 0);
        iters.assign(k.B, -1);  // QLD does not report an iteration count
        xl = Eigen::VectorXd::Constant(k.n, -1e20);
        xu = Eigen::VectorXd::Constant(k.n, 1e20);
    }

    void solve(int i) override
    {
        Q = Eigen::Map<const RowMat>(k.Qi(i), k.n, k.n);
        c = Eigen::Map<const Eigen::VectorXd>(k.qi(i), k.n);
        Aeq = Eigen::Map<const RowMat>(k.Ai(i), k.m, k.n);
        beq = Eigen::Map<const Eigen::VectorXd>(k.bi(i), k.m);
        Ain = Eigen::Map<const RowMat>(k.Gi(i), k.p, k.n);
        bin = Eigen::Map<const Eigen::VectorXd>(k.hi(i), k.p);
        bool ok = qld.solve(Q, c, Aeq, beq, Ain, bin, xl, xu);
        Eigen::Map<Eigen::VectorXd>(x.data() + size_t(i) * k.n, k.n) = qld.result();
        status[i] = ok ? 1 : -qld.fail();
    }
};

static std::unique_ptr<Runner> make(const std::string& name, const Bank& k)
{
    if (name == "piqp_f64") return std::make_unique<PiqpRunner<double>>(k, 0.0);
    if (name == "piqp_f64tol5") return std::make_unique<PiqpRunner<double>>(k, 1e-5);
    if (name == "piqp_f32") return std::make_unique<PiqpRunner<float>>(k, 1e-4f);
    if (name == "piqp_f32tol5") return std::make_unique<PiqpRunner<float>>(k, 1e-5f);
    if (name == "quadprog") return std::make_unique<QuadprogRunner>(k);
    if (name == "qld") return std::make_unique<QldRunner>(k);
    std::fprintf(stderr, "unknown solver %s\n", name.c_str());
    std::exit(2);
}

int main(int argc, char** argv)
{
    if (argc < 6) {
        std::fprintf(stderr, "usage: %s problems.bin solver repeats out.bin batch...\n", argv[0]);
        return 2;
    }
    Bank k = load(argv[1]);
    std::string name = argv[2];
    int repeats = std::atoi(argv[3]);
    std::vector<int> batches;
    for (int a = 5; a < argc; ++a) batches.push_back(std::atoi(argv[a]));

    auto runner = make(name, k);
    int maxB = 0;
    for (int B : batches) {
        if (B > k.B) { std::fprintf(stderr, "batch %d > bank %d\n", B, k.B); return 2; }
        maxB = std::max(maxB, B);
        auto pass = [&] { for (int i = 0; i < B; ++i) runner->solve(i); };
        pass();  // warm-up
        std::printf("batch %d", B);
        for (int r = 0; r < repeats; ++r) {
            auto t0 = std::chrono::steady_clock::now();
            pass();
            auto t1 = std::chrono::steady_clock::now();
            std::printf(" %.6f", std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        std::printf("\n");
        std::fflush(stdout);
    }

    std::vector<double> single_us(maxB);
    for (int i = 0; i < maxB; ++i) runner->solve(i);  // warm-up
    for (int i = 0; i < maxB; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        runner->solve(i);
        auto t1 = std::chrono::steady_clock::now();
        single_us[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();
    }

    std::ofstream o(argv[4], std::ios::binary);
    o.write(reinterpret_cast<const char*>(runner->x.data()), sizeof(double) * size_t(maxB) * k.n);
    o.write(reinterpret_cast<const char*>(runner->status.data()), sizeof(int32_t) * maxB);
    o.write(reinterpret_cast<const char*>(runner->iters.data()), sizeof(int32_t) * maxB);
    o.write(reinterpret_cast<const char*>(single_us.data()), sizeof(double) * maxB);
    return 0;
}
