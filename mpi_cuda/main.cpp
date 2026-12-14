#define NOMINMAX
#include <mpi.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <cstring>
#include <algorithm>

using namespace std;

extern "C" {
#ifdef PROFILE
    void gpu_get_timings(double*, double*, double*, double*, double*, double*, double*, double*);
#endif
    void gpu_select_device(int rank, int devicesPerNode);
    double* gpu_alloc(size_t count);
    void gpu_free(double* ptr);
    void gpu_memset_zero(double* ptr, size_t count);
    void gpu_copy_h2d(double* dst, const double* src, size_t count);
    void gpu_copy_d2h(double* dst, const double* src, size_t count);
    void gpu_applyA(const double* u, double* res, const double* Q, int locNx, int locNy, int strideY, double ix, double iy);
    double gpu_scalar_local(const double* a, const double* b, int locNx, int locNy, int strideY);
    void gpu_precond(const double* r, double* z, const double* Q, int locNx, int locNy, int strideY, double ix, double iy);
    void gpu_sub(const double* B, const double* Ap, double* r, int locNx, int locNy, int strideY);
    void gpu_update_wr(double* w, double* r, const double* p, const double* Ap, double alpha, int locNx, int locNy, int strideY);
    void gpu_update_p(double* p, const double* z, double beta, int locNx, int locNy, int strideY);
    void gpu_copy_d2d(double* dst, const double* src, size_t count);
    void gpu_row_d2h(double*, const double*, int, int, int);
    void gpu_row_h2d(double*, const double*, int, int, int);
    void gpu_col_d2h(double*, const double*, int, int, int);
    void gpu_col_h2d(double*, const double*, int, int, int);
}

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
    size_t sz;

    double* Q, * F, * B, * v0;
    double* w, * r, * z, * p, * Ap;
    vector<double> sendLeft, recvLeft, sendRight, recvRight;
    vector<double> sendBottom, recvBottom, sendTop, recvTop;
    double haloTime = 0.0;

    Solver(int m, int n, MpiContext& info) : M(m), N(n), mpi(info) {
        hx = 2.0 / M;
        hy = 2.0 / N;
        eps = max(hx, hy) * max(hx, hy);

        Nx = mpi.loc_Nx + 2;
        Ny = mpi.loc_Ny + 2;
        sz = (size_t)Nx * Ny;

        Q = gpu_alloc(sz);
        F = gpu_alloc(sz);
        B = gpu_alloc(sz);
        v0 = gpu_alloc(sz);
        w = gpu_alloc(sz);
        r = gpu_alloc(sz);
        z = gpu_alloc(sz);
        p = gpu_alloc(sz);
        Ap = gpu_alloc(sz);

        for (double* ptr : { Q, F, B, v0, w, r, z, p, Ap }) gpu_memset_zero(ptr, sz);
    }

    ~Solver() {
        for (double* ptr : { Q, F, B, v0, w, r, z, p, Ap }) gpu_free(ptr);
    }

    int idHost(int i, int j) { return i * Ny + j; }
    double xCoord(int i) { return -1.0 + (mpi.start_x + i - 1) * hx; }
    double yCoord(int j) { return -1.0 + (mpi.start_y + j - 1) * hy; }

    double getFrac(int i, int j) {
        const double x0 = xCoord(i) - 0.5 * hx;
        const double x1 = xCoord(i) + 0.5 * hx;
        const double y0 = yCoord(j) - 0.5 * hy;
        const double y1 = yCoord(j) + 0.5 * hy;
        const double xc = xCoord(i);
        const double yc = yCoord(j);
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

    void initHostThenUpload() {
        vector<double> hQ(sz, 0), hF(sz, 0), hB(sz, 0), hV0(sz, 0);
        double invEps2 = 1.0 / (eps * eps);

        for (int i = 0; i < Nx; i++)
            for (int j = 0; j < Ny; j++)
                hV0[idHost(i, j)] = sin(xCoord(i) + yCoord(j));

        for (int i = 1; i <= mpi.loc_Nx; i++) {
            for (int j = 1; j <= mpi.loc_Ny; j++) {
                int k = idHost(i, j);
                int gi = mpi.start_x + i - 1;
                int gj = mpi.start_y + j - 1;
                double frac = getFrac(i, j);
                hQ[k] = (1.0 - frac) * invEps2;
                hF[k] = frac;
                hB[k] = hF[k] + hQ[k] * hV0[k];
                if (gi == 1)     hB[k] += hV0[idHost(i - 1, j)] / (hx * hx);
                if (gi == M - 1) hB[k] += hV0[idHost(i + 1, j)] / (hx * hx);
                if (gj == 1)     hB[k] += hV0[idHost(i, j - 1)] / (hy * hy);
                if (gj == N - 1) hB[k] += hV0[idHost(i, j + 1)] / (hy * hy);
            }
        }
        gpu_copy_h2d(Q, hQ.data(), sz);
        gpu_copy_h2d(F, hF.data(), sz);
        gpu_copy_h2d(B, hB.data(), sz);
        gpu_copy_h2d(v0, hV0.data(), sz);
    }

    double scalar(const double* a, const double* b) {
        double local = gpu_scalar_local(a, b, mpi.loc_Nx, mpi.loc_Ny, Ny);
        double global = 0;
        MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_SUM, mpi.cart_comm);
        return global * hx * hy;
    }

    void precond() {
        double ix = 1.0 / (hx * hx), iy = 1.0 / (hy * hy);
        gpu_precond(r, z, Q, mpi.loc_Nx, mpi.loc_Ny, Ny, ix, iy);
    }

    void updateHalo(double* v) {
        double t0 = MPI_Wtime();

        sendLeft.resize(mpi.loc_Ny);   recvLeft.resize(mpi.loc_Ny);
        sendRight.resize(mpi.loc_Ny);  recvRight.resize(mpi.loc_Ny);
        sendBottom.resize(mpi.loc_Nx); recvBottom.resize(mpi.loc_Nx);
        sendTop.resize(mpi.loc_Nx);    recvTop.resize(mpi.loc_Nx);

        gpu_row_d2h(sendLeft.data(), v, 1, mpi.loc_Ny, Ny);
        gpu_row_d2h(sendRight.data(), v, mpi.loc_Nx, mpi.loc_Ny, Ny);
        gpu_col_d2h(sendBottom.data(), v, 1, mpi.loc_Nx, Ny);
        gpu_col_d2h(sendTop.data(), v, mpi.loc_Ny, mpi.loc_Nx, Ny);

        MPI_Request rq[8]; int n = 0;
        MPI_Irecv(recvLeft.data(), mpi.loc_Ny, MPI_DOUBLE, mpi.left, 0, mpi.cart_comm, &rq[n++]);
        MPI_Irecv(recvRight.data(), mpi.loc_Ny, MPI_DOUBLE, mpi.right, 1, mpi.cart_comm, &rq[n++]);
        MPI_Isend(sendLeft.data(), mpi.loc_Ny, MPI_DOUBLE, mpi.left, 1, mpi.cart_comm, &rq[n++]);
        MPI_Isend(sendRight.data(), mpi.loc_Ny, MPI_DOUBLE, mpi.right, 0, mpi.cart_comm, &rq[n++]);
        MPI_Irecv(recvBottom.data(), mpi.loc_Nx, MPI_DOUBLE, mpi.bottom, 2, mpi.cart_comm, &rq[n++]);
        MPI_Irecv(recvTop.data(), mpi.loc_Nx, MPI_DOUBLE, mpi.top, 3, mpi.cart_comm, &rq[n++]);
        MPI_Isend(sendBottom.data(), mpi.loc_Nx, MPI_DOUBLE, mpi.bottom, 3, mpi.cart_comm, &rq[n++]);
        MPI_Isend(sendTop.data(), mpi.loc_Nx, MPI_DOUBLE, mpi.top, 2, mpi.cart_comm, &rq[n++]);
        MPI_Waitall(n, rq, MPI_STATUSES_IGNORE);

        gpu_row_h2d(v, recvLeft.data(), 0, mpi.loc_Ny, Ny);
        gpu_row_h2d(v, recvRight.data(), mpi.loc_Nx + 1, mpi.loc_Ny, Ny);
        gpu_col_h2d(v, recvBottom.data(), 0, mpi.loc_Nx, Ny);
        gpu_col_h2d(v, recvTop.data(), mpi.loc_Ny + 1, mpi.loc_Nx, Ny);

        haloTime += MPI_Wtime() - t0;
    }

    int solve(int maxIter = 100000, double delta = 1e-10) {
        maxIter = min(maxIter, (M - 1) * (N - 1));
        double ix = 1.0 / (hx * hx), iy = 1.0 / (hy * hy);

        gpu_applyA(w, Ap, Q, mpi.loc_Nx, mpi.loc_Ny, Ny, ix, iy);
        gpu_sub(B, Ap, r, mpi.loc_Nx, mpi.loc_Ny, Ny);
        precond();
        gpu_copy_d2d(p, z, sz);
        double rz = scalar(r, z);

        for (int iter = 0; iter < maxIter; iter++) {
            updateHalo(p);
            gpu_applyA(p, Ap, Q, mpi.loc_Nx, mpi.loc_Ny, Ny, ix, iy);
            double denom = scalar(p, Ap);
            if (denom <= 0) return -1;
            double alpha = rz / denom;

            gpu_update_wr(w, r, p, Ap, alpha, mpi.loc_Nx, mpi.loc_Ny, Ny);

            double chNorm = fabs(alpha) * sqrt(scalar(p, p));
            if (chNorm < delta) {
                if (mpi.rank == 0)
                    cout << "Iterations: " << iter + 1 << "\nChange norm (energy): " << chNorm << "\n";
                return iter + 1;
            }

            precond();
            double rzNew = scalar(r, z);
            double beta = rzNew / rz;
            gpu_update_p(p, z, beta, mpi.loc_Nx, mpi.loc_Ny, Ny);
            rz = rzNew;
        }
        return -1;
    }
};

static void chooseDims(int P, int Nx, int Ny, int dims[2]) {
    double best = 1e300;
    dims[0] = P;
    dims[1] = 1;
    for (int px = 1; px <= P; px++) {
        if (P % px) continue;
        int py = P / px;
        double ratio = (double(Nx) / px) / (double(Ny) / py);
        double score = fabs(log(ratio));
        if (score < best - 1e-12) { best = score; dims[0] = px; dims[1] = py; }
    }
}

int main(int argc, char** argv) {
    double tInitStart = MPI_Wtime(); 

    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);

    MpiContext mpi;
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi.rank);
    MPI_Comm_size(MPI_COMM_WORLD, &mpi.size);

    int M = argc > 1 ? atoi(argv[1]) : 80;
    int N = argc > 2 ? atoi(argv[2]) : 80;
    int devicesPerNode = argc > 3 ? atoi(argv[3]) : 2;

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

    gpu_select_device(mpi.rank, devicesPerNode);

    double tInitEnd = MPI_Wtime(); 

    double elapsed = 0.0;
    int iters = 0;

    {
        Solver s(M, N, mpi);
        s.initHostThenUpload();
        MPI_Barrier(mpi.cart_comm);
        double t0 = MPI_Wtime();
        iters = s.solve(100000, 1e-10);
        elapsed = MPI_Wtime() - t0;

#ifdef PROFILE
        double tApplyA, tScalar, tPrecond, tSub, tUpdateWR, tUpdateP, tH2D, tD2H;
        gpu_get_timings(&tApplyA, &tScalar, &tPrecond, &tSub, &tUpdateWR, &tUpdateP, &tH2D, &tD2H);

        double tHalo = s.haloTime;
        double vals[9] = { tApplyA, tScalar, tPrecond, tSub, tUpdateWR, tUpdateP, tH2D, tD2H, tHalo };
        double maxVals[9];
        MPI_Reduce(vals, maxVals, 9, MPI_DOUBLE, MPI_MAX, 0, mpi.cart_comm);

        if (mpi.rank == 0) {
            cout << "--- Детальные времена ---\n";
            cout << "applyA: " << maxVals[0] << " s\n"
                << "scalar (редукции): " << maxVals[1] << " s\n"
                << "precond: " << maxVals[2] << " s\n"
                << "sub (r=B-Ap): " << maxVals[3] << " s\n"
                << "update w,r: " << maxVals[4] << " s\n"
                << "update p: " << maxVals[5] << " s\n"
                << "copy H2D (init): " << maxVals[6] << " s\n"
                << "copy D2H: " << maxVals[7] << " s\n"
                << "обмен ореолами (halo): " << maxVals[8] << " s\n"
                << "сумма частей: " << (maxVals[0] + maxVals[1] + maxVals[2] + maxVals[3] + maxVals[4] + maxVals[5] + maxVals[6] + maxVals[7] + maxVals[8]) << " s\n"
                << "общее время solve(): " << elapsed << " s\n";
        }
#endif

        if (mpi.rank == 0) {
            cout << "Init time: " << (tInitEnd - tInitStart) << " s\n";
            if (iters > 0)
                cout << "Solved in " << iters << " iterations, time " << elapsed << " s\n";
            else
                cout << "Failed to converge!\n";
        }
    }

    double tFinalStart = MPI_Wtime(); 
    MPI_Finalize();
    double tFinalEnd = MPI_Wtime();
    if (mpi.rank == 0) {
        cout << "Finalize time: " << (tFinalEnd - tFinalStart) << " s\n";
    }

    return 0;
}