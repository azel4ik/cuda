#define NOMINMAX
#include <mpi.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <algorithm>
#include <sstream>

using namespace std;

struct MpiContext {
    int rank, size;
    int dims[2], periods[2];
    int coords[2];
    int left, right, top, bottom;
    int loc_Nx, loc_Ny;
    int start_x, start_y;
    MPI_Comm cart_comm;
};

struct Solver {
    int M, N;
    double hx, hy, eps;
    int Nx, Ny;
    MpiContext mpi;
    MPI_Datatype colType;

    vector<double> Q, F, B, v0;
    vector<double> w, r, z, p, Ap, Aw;

    Solver(int m, int n, MpiContext& info) : M(m), N(n), mpi(info) {
        hx = 2.0 / M;
        hy = 2.0 / N;
        eps = max(hx, hy) * max(hx, hy);

        Nx = mpi.loc_Nx + 2;
        Ny = mpi.loc_Ny + 2;
        MPI_Type_vector(mpi.loc_Nx, 1, Ny, MPI_DOUBLE, &colType);
        MPI_Type_commit(&colType);
        int sz = Nx * Ny;

        Q.assign(sz, 0);
        F.assign(sz, 0);
        B.assign(sz, 0);
        v0.assign(sz, 0);
        w.assign(sz, 0);
        r.assign(sz, 0);
        z.assign(sz, 0);
        p.assign(sz, 0);
        Ap.assign(sz, 0);
        Aw.assign(sz, 0);
    }

    int id(int i, int j) { return i * Ny + j; }
    double x(int i) { return -1.0 + (mpi.start_x + i - 1) * hx; }
    double y(int j) { return -1.0 + (mpi.start_y + j - 1) * hy; }

    double getFrac(int i, int j) {
        const double x0 = x(i) - 0.5 * hx;
        const double x1 = x(i) + 0.5 * hx;
        const double y0 = y(j) - 0.5 * hy;
        const double y1 = y(j) + 0.5 * hy;
        const double xc = x(i);
        const double yc = y(j);
        const double cellArea = hx * hy;
        const double epsGeom = 1e-12;
        const double dx = xc - 1.0;
        const double dy = yc - 1.0;
        const double dist = sqrt(dx * dx + dy * dy);
        const double halfDiag = 0.5 * sqrt(hx * hx + hy * hy);

        if (dist - halfDiag >= 1.0) return 1.0;
        if (dist + halfDiag <= 1.0) return 0.0;

        using Point = pair<double, double>;
        vector<Point> pts;
        auto addPoint = [&](double px, double py) {
            if (px < x0 - epsGeom || px > x1 + epsGeom || py < y0 - epsGeom || py > y1 + epsGeom) return;
            for (const auto& p : pts) {
                if (fabs(p.first - px) < epsGeom && fabs(p.second - py) < epsGeom) return;
            }
            pts.push_back({ px, py });
        };

        for (double xb : {x0, x1}) {
            double val = 1.0 - (xb - 1.0) * (xb - 1.0);
            if (val >= -epsGeom) {
                val = max(0.0, val);
                double d = sqrt(val);
                addPoint(xb, 1.0 - d);
                addPoint(xb, 1.0 + d);
            }
        }
        for (double yb : {y0, y1}) {
            double val = 1.0 - (yb - 1.0) * (yb - 1.0);
            if (val >= -epsGeom) {
                val = max(0.0, val);
                double d = sqrt(val);
                addPoint(1.0 - d, yb);
                addPoint(1.0 + d, yb);
            }
        }
        if (pts.size() < 2) return (dist < 1.0) ? 0.0 : 1.0;

        size_t ia = 0, ib = 1;
        double maxDist2 = -1.0;
        for (size_t a = 0; a < pts.size(); a++) {
            for (size_t b = a + 1; b < pts.size(); ++b) {
                double vx = pts[a].first - pts[b].first;
                double vy = pts[a].second - pts[b].second;
                double d2 = vx * vx + vy * vy;
                if (d2 > maxDist2) {
                    maxDist2 = d2;
                    ia = a;
                    ib = b;
                }
            }
        }
        const Point A = pts[ia];
        const Point B = pts[ib];
        auto side = [&](const Point& p) {return (B.first - A.first) * (p.second - A.second) - (B.second - A.second) * (p.first - A.first); };
        const double centerSide = side({ 1.0, 1.0 });
        vector<Point> poly = { {x0, y0}, {x1, y0}, {x1, y1}, {x0, y1} };
        vector<Point> clipped;

        for (size_t k = 0; k < poly.size(); k++) {
            const Point P = poly[k];
            const Point R = poly[(k + 1) % poly.size()];
            const double sP = side(P);
            const double sR = side(R);
            const bool inP = centerSide * sP >= -epsGeom;
            const bool inR = centerSide * sR >= -epsGeom;
            if (inP) clipped.push_back(P);
            if (inP != inR) {
                const double denom = sP - sR;
                if (fabs(denom) > epsGeom) {
                    const double t = sP / denom;
                    clipped.push_back({ P.first + t * (R.first - P.first), P.second + t * (R.second - P.second) });
                }
            }
        }
        double S_circle = 0.0;
        if (clipped.size() >= 3) {
            for (size_t k = 0; k < clipped.size(); k++) {
                const Point& P = clipped[k];
                const Point& R = clipped[(k + 1) % clipped.size()];
                S_circle += P.first * R.second - R.first * P.second;
            }
            S_circle = 0.5 * fabs(S_circle);
        }
        S_circle = max(0.0, min(cellArea, S_circle));
        return 1.0 - S_circle / cellArea;
    }

    void init() {
        double invEps2 = 1.0 / (eps * eps);

        for (int i = 0; i <= Nx - 1; i++) {
            for (int j = 0; j <= Ny - 1; j++) {
                v0[id(i, j)] = sin(x(i) + y(j));
            }
        }
        for (int i = 1; i <= mpi.loc_Nx; i++) {
            for (int j = 1; j <= mpi.loc_Ny; j++) {
                int k = id(i, j);
                int gi = mpi.start_x + i - 1;
                int gj = mpi.start_y + j - 1;
                double frac = getFrac(i, j);
                Q[k] = (1.0 - frac) * invEps2;
                F[k] = frac;
                B[k] = F[k] + Q[k] * v0[k];

                if (gi == 1)     B[k] += v0[id(i - 1, j)] / (hx * hx);
                if (gi == M - 1) B[k] += v0[id(i + 1, j)] / (hx * hx);
                if (gj == 1)     B[k] += v0[id(i, j - 1)] / (hy * hy);
                if (gj == N - 1) B[k] += v0[id(i, j + 1)] / (hy * hy);
            }
        }
    }

    void updater(vector<double>& v) {
        MPI_Request rq[8];
        int n = 0;
        double* d = v.data();
        MPI_Comm c = mpi.cart_comm;

        MPI_Irecv(d + id(0, 1), mpi.loc_Ny, MPI_DOUBLE, mpi.left, 0, c, &rq[n++]);
        MPI_Irecv(d + id(mpi.loc_Nx + 1, 1), mpi.loc_Ny, MPI_DOUBLE, mpi.right, 1, c, &rq[n++]);
        MPI_Isend(d + id(1, 1), mpi.loc_Ny, MPI_DOUBLE, mpi.left, 1, c, &rq[n++]);
        MPI_Isend(d + id(mpi.loc_Nx, 1), mpi.loc_Ny, MPI_DOUBLE, mpi.right, 0, c, &rq[n++]);

        MPI_Irecv(d + id(1, 0), 1, colType, mpi.bottom, 2, c, &rq[n++]);
        MPI_Irecv(d + id(1, mpi.loc_Ny + 1), 1, colType, mpi.top, 3, c, &rq[n++]);
        MPI_Isend(d + id(1, 1), 1, colType, mpi.bottom, 3, c, &rq[n++]);
        MPI_Isend(d + id(1, mpi.loc_Ny), 1, colType, mpi.top, 2, c, &rq[n++]);
        MPI_Waitall(8, rq, MPI_STATUSES_IGNORE);
    }

    void applyA(const vector<double>& u, vector<double>& res) {
        double ix = 1.0 / (hx * hx);
        double iy = 1.0 / (hy * hy);

        for (int i = 1; i <= mpi.loc_Nx; i++) {
            for (int j = 1; j <= mpi.loc_Ny; j++) {
                int k = id(i, j);
                res[k] = (2 * ix + 2 * iy + Q[k]) * u[k] - ix * (u[id(i - 1, j)] + u[id(i + 1, j)]) - iy * (u[id(i, j - 1)] + u[id(i, j + 1)]);
            }
        }
    }

    double scalar(const vector<double>& a, const vector<double>& b) {
        double local_sum = 0;
        double global_sum = 0;
        for (int i = 1; i <= mpi.loc_Nx; i++) {
            for (int j = 1; j <= mpi.loc_Ny; j++) {
                local_sum += a[id(i, j)] * b[id(i, j)];
            }
        }
        MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, mpi.cart_comm);
        return global_sum * hx * hy;
    }

    void precond() {
        double ix = 1.0 / (hx * hx);
        double iy = 1.0 / (hy * hy);
        for (int i = 1; i <= mpi.loc_Nx; i++) {
            for (int j = 1; j <= mpi.loc_Ny; j++) {
                int k = id(i, j);
                z[k] = r[k] / (2 * ix + 2 * iy + Q[k]);
            }
        }
    }

    int solve(int maxIter = 100000, double delta = 1e-10) {
        maxIter = min(maxIter, (M - 1) * (N - 1));

        applyA(w, Ap);
        for (int i = 1; i <= mpi.loc_Nx; i++) {
            for (int j = 1; j <= mpi.loc_Ny; j++) {
                r[id(i, j)] = B[id(i, j)] - Ap[id(i, j)];
            }
        }

        precond();
        p = z;
        double rz = scalar(r, z);

        for (int iter = 0; iter < maxIter; iter++) {
            updater(p);
            applyA(p, Ap);
            double denom = scalar(p, Ap);
            if (denom <= 0) return -1;
            double alpha = rz / denom;

            double lpp = 0;
            for (int i = 1; i <= mpi.loc_Nx; i++) {
                for (int j = 1; j <= mpi.loc_Ny; j++) {
                    int k = id(i, j);
                    w[k] += alpha * p[k];
                    r[k] -= alpha * Ap[k];
                    lpp += p[k] * p[k];
                }
            }
            precond();

            double lrz = 0
            for (int i = 1; i <= mpi.loc_Nx; i++) {
                for (int j = 1; j <= mpi.loc_Ny; j++) {
                    lrz += r[id(i, j)] * z[id(i, j)];
                }
            }
            double loc[2] = { lrz, lpp }, glob[2];
            MPI_Allreduce(loc, glob, 2, MPI_DOUBLE, MPI_SUM, mpi.cart_comm);

            double rzNew = glob[0] * hx * hy;
            double chNorm = fabs(alpha) * sqrt(glob[1] * hx * hy);
            if (chNorm < delta) {
                if (mpi.rank == 0) cout << "Iterations: " << iter + 1 << "\nChange norm (energy): " << chNorm << "\n";
                return iter + 1;
            }
            double beta = rzNew / rz;
            for (int i = 1; i <= mpi.loc_Nx; i++) {
                for (int j = 1; j <= mpi.loc_Ny; j++) {
                    p[id(i, j)] = z[id(i, j)] + beta * p[id(i, j)];
                }
            }
            rz = rzNew;
        }
        return -1;
    }

    void save(string fname) {
        stringstream ss;
        ss << fname << "_rank" << mpi.rank << ".txt";
        ofstream out(ss.str());
        out << setprecision(12);
        for (int i = 1; i <= mpi.loc_Nx; i++) {
            for (int j = 1; j <= mpi.loc_Ny; j++) {
                int gi = mpi.start_x + i - 1;
                int gj = mpi.start_y + j - 1;
                out << gi << " " << gj << " " << x(i) << " " << y(j) << " " << w[id(i, j)] << "\n";
            }
            out << "\n";
        }
    }
};

void run(int M, int N, MpiContext& mpi, double delta, int doSave, int threads) {
    omp_set_num_threads(threads);
    Solver s(M, N, mpi);
    s.init();
    if (mpi.rank == 0) cout << "--- Grid: " << M << "x" << N << ", Eps: " << s.eps << ", Threads/process: " << threads << " ---\n";
    MPI_Barrier(mpi.cart_comm);
    double start = MPI_Wtime();
    int iters = s.solve(100000, delta);
    double local_elapsed = MPI_Wtime() - start;
    double elapsed = 0.0;

    MPI_Reduce(&local_elapsed, &elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, mpi.cart_comm);
    if (mpi.rank == 0) {
        if (iters > 0) cout << "Solved in " << iters << " iterations.\nElapsed time: " << elapsed << " seconds\n";
        else cout << "Failed to converge!\n";
    }
    if (iters > 0 && doSave) {
        s.save("solution_mpi_" + to_string(M) + "x" + to_string(N));
        if (mpi.rank == 0) cout << "Saved solutions to files.\n";
    }
}

static void chooseDims(int P, int Nx, int Ny, int dims[2]) {
    double best = 1e300;
    dims[0] = P; 
    dims[1] = 1;
    for (int px = 1; px <= P; px++) {
        if (P % px) continue;
        int py = P / px;
        double ratio = (double(Nx) / px) / (double(Ny) / py);
        double score = fabs(log(ratio));
        if (score < best - 1e-12) {
            best = score;
            dims[0] = px;
            dims[1] = py;
        }
    }
}

int main(int argc, char** argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MpiContext mpi;
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi.rank);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi.size);

    int M = argc > 1 ? atoi(argv[1]) : 80;
    int N = argc > 2 ? atoi(argv[2]) : 80;
    double delta = argc > 3 ? atof(argv[3]) : 1e-10;
    int doSave = argc > 4 ? atoi(argv[4]) : 0;
    int threads = argc > 5 ? atoi(argv[5]) : 4;

    chooseDims(mpi.size, M - 1, N - 1, mpi.dims);
    mpi.periods[0] = mpi.periods[1] = 0;
    MPI_Cart_create(MPI_COMM_WORLD, 2, mpi.dims, mpi.periods, 0, &mpi.cart_comm);
    MPI_Comm_rank(mpi.cart_comm, &mpi.rank);
    MPI_Cart_coords(mpi.cart_comm, mpi.rank, 2, mpi.coords);

    MPI_Cart_shift(mpi.cart_comm, 0, 1, &mpi.left, &mpi.right);
    MPI_Cart_shift(mpi.cart_comm, 1, 1, &mpi.bottom, &mpi.top);

    int Px = mpi.dims[0], Py = mpi.dims[1];
    int Nx = M - 1, Ny = N - 1;
    int base_x = Nx / Px, rem_x = Nx % Px;
    int base_y = Ny / Py, rem_y = Ny % Py;

    mpi.loc_Nx = base_x + (mpi.coords[0] < rem_x ? 1 : 0);
    mpi.loc_Ny = base_y + (mpi.coords[1] < rem_y ? 1 : 0);
    mpi.start_x = 1 + mpi.coords[0] * base_x + min(mpi.coords[0], rem_x);
    mpi.start_y = 1 + mpi.coords[1] * base_y + min(mpi.coords[1], rem_y);

    run(M, N, mpi, delta, doSave, threads);
    MPI_Finalize();
    return 0;
}