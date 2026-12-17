#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace std;

#define CUDA_CHECK(call) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
        exit(1); \
    } \
} while (0)

#ifdef PROFILE
static double g_tApplyA = 0, g_tScalar = 0, g_tPrecond = 0;
static double g_tSub = 0, g_tUpdateWR = 0, g_tUpdateP = 0;
static double g_tH2D = 0, g_tD2H = 0;
static cudaEvent_t g_evStart, g_evStop;
static bool g_evInit = false;

static void ensureEvents() {
    if (!g_evInit) {
        CUDA_CHECK(cudaEventCreate(&g_evStart));
        CUDA_CHECK(cudaEventCreate(&g_evStop));
        g_evInit = true;
    }
}

static double timeIt() {
    float ms = 0;
    CUDA_CHECK(cudaEventRecord(g_evStop));
    CUDA_CHECK(cudaEventSynchronize(g_evStop));
    cudaEventElapsedTime(&ms, g_evStart, g_evStop);
    return ms / 1000.0;
}

#define PROF_START() do { ensureEvents(); CUDA_CHECK(cudaEventRecord(g_evStart)); } while(0)
#define PROF_STOP(acc) do { acc += timeIt(); } while(0)
#else
#define PROF_START()
#define PROF_STOP(acc)
#endif

extern "C" {

void gpu_select_device(int rank, int devicesPerNode) {
    int deviceCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&deviceCount));
    int dev = rank % (devicesPerNode > 0 ? devicesPerNode : deviceCount);
    CUDA_CHECK(cudaSetDevice(dev));

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    printf("[rank %d] using GPU %d: %s (compute %d.%d)\n",
           rank, dev, prop.name, prop.major, prop.minor);
}

double* gpu_alloc(size_t count) {
    double* ptr = NULL;
    CUDA_CHECK(cudaMalloc((void**)&ptr, count * sizeof(double)));
    return ptr;
}

void gpu_free(double* ptr) {
    if (ptr) CUDA_CHECK(cudaFree(ptr));
}

void gpu_memset_zero(double* ptr, size_t count) {
    CUDA_CHECK(cudaMemset(ptr, 0, count * sizeof(double)));
}

void gpu_copy_h2d(double* dst, const double* src, size_t count) {
    PROF_START();
    CUDA_CHECK(cudaMemcpy(dst, src, count * sizeof(double), cudaMemcpyHostToDevice));
    PROF_STOP(g_tH2D);
}

void gpu_copy_d2h(double* dst, const double* src, size_t count) {
    PROF_START();
    CUDA_CHECK(cudaMemcpy(dst, src, count * sizeof(double), cudaMemcpyDeviceToHost));
    PROF_STOP(g_tD2H);
}

} // extern "C"

__global__ void applyAKernel(const double* u, double* res, const double* Q,
                              int locNx, int locNy, int strideY,
                              double ix, double iy)
{
    int i = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int j = blockIdx.x * blockDim.x + threadIdx.x + 1;
    if (i > locNx || j > locNy) return;

    int k = i * strideY + j;
    res[k] = (2 * ix + 2 * iy + Q[k]) * u[k]
            - ix * (u[k - strideY] + u[k + strideY])
            - iy * (u[k - 1] + u[k + 1]);
}

extern "C" void gpu_applyA(const double* u, double* res, const double* Q,
                            int locNx, int locNy, int strideY,
                            double ix, double iy)
{
    PROF_START();
    dim3 block(16, 16);
    dim3 grid((locNy + block.x - 1) / block.x, (locNx + block.y - 1) / block.y);
    applyAKernel<<<grid, block>>>(u, res, Q, locNx, locNy, strideY, ix, iy);
    CUDA_CHECK(cudaGetLastError());
    PROF_STOP(g_tApplyA);
}

__device__ double atomicAddDouble(double* address, double val) {
    unsigned long long* addr_ull = (unsigned long long*)address;
    unsigned long long old = *addr_ull, assumed;
    do {
        assumed = old;
        old = atomicCAS(addr_ull, assumed,
            __double_as_longlong(val + __longlong_as_double(assumed)));
    } while (assumed != old);
    return __longlong_as_double(old);
}

__global__ void scalarKernel(const double* a, const double* b, double* partial,
                              int locNx, int locNy, int strideY)
{
    int i = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int j = blockIdx.x * blockDim.x + threadIdx.x + 1;

    double val = 0.0;
    if (i <= locNx && j <= locNy) {
        int k = i * strideY + j;
        val = a[k] * b[k];
    }

    for (int offset = 16; offset > 0; offset >>= 1)
        val += __shfl_down(val, offset);

    int linearTid = threadIdx.y * blockDim.x + threadIdx.x;
    int lane = linearTid & 31;
    if (lane == 0) {
        int warpInBlock = linearTid >> 5;
        int warpsPerBlock = (blockDim.x * blockDim.y) >> 5;
        int blockId = blockIdx.y * gridDim.x + blockIdx.x;
        partial[(size_t)blockId * warpsPerBlock + warpInBlock] = val;
    }
}

extern "C" double gpu_scalar_local(const double* a, const double* b,
                                    int locNx, int locNy, int strideY)
{
    PROF_START();

    dim3 block(16, 16);
    dim3 grid((locNy + block.x - 1) / block.x, (locNx + block.y - 1) / block.y);
    int warpsPerBlock = (block.x * block.y) / 32;
    size_t numWarps = (size_t)grid.x * grid.y * warpsPerBlock;

    static double* d_partial = NULL;
    static size_t d_partial_cap = 0;
    if (numWarps > d_partial_cap) {
        if (d_partial) cudaFree(d_partial);
        CUDA_CHECK(cudaMalloc(&d_partial, numWarps * sizeof(double)));
        d_partial_cap = numWarps;
    }

    scalarKernel<<<grid, block>>>(a, b, d_partial, locNx, locNy, strideY);
    CUDA_CHECK(cudaGetLastError());

    static vector<double> h_partial;
    h_partial.resize(numWarps);
    CUDA_CHECK(cudaMemcpy(h_partial.data(), d_partial, numWarps * sizeof(double), cudaMemcpyDeviceToHost));

    double sum = 0.0;
    for (size_t k = 0; k < numWarps; k++) sum += h_partial[k];

    PROF_STOP(g_tScalar);
    return sum;
}

__global__ void precondKernel(const double* r, double* z, const double* Q,
                               int locNx, int locNy, int strideY,
                               double ix, double iy)
{
    int i = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int j = blockIdx.x * blockDim.x + threadIdx.x + 1;
    if (i > locNx || j > locNy) return;
    int k = i * strideY + j;
    z[k] = r[k] / (2 * ix + 2 * iy + Q[k]);
}

extern "C" void gpu_precond(const double* r, double* z, const double* Q,
                             int locNx, int locNy, int strideY,
                             double ix, double iy)
{
    PROF_START();
    dim3 block(16, 16);
    dim3 grid((locNy + block.x - 1) / block.x, (locNx + block.y - 1) / block.y);
    precondKernel<<<grid, block>>>(r, z, Q, locNx, locNy, strideY, ix, iy);
    CUDA_CHECK(cudaGetLastError());
    PROF_STOP(g_tPrecond);
}

__global__ void subKernel(const double* B, const double* Ap, double* r,
                           int locNx, int locNy, int strideY)
{
    int i = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int j = blockIdx.x * blockDim.x + threadIdx.x + 1;
    if (i > locNx || j > locNy) return;
    int k = i * strideY + j;
    r[k] = B[k] - Ap[k];
}
extern "C" void gpu_sub(const double* B, const double* Ap, double* r,
                         int locNx, int locNy, int strideY) {
    PROF_START();
    dim3 block(16, 16);
    dim3 grid((locNy + block.x - 1) / block.x, (locNx + block.y - 1) / block.y);
    subKernel<<<grid, block>>>(B, Ap, r, locNx, locNy, strideY);
    CUDA_CHECK(cudaGetLastError());
    PROF_STOP(g_tSub);
}

__global__ void updateWRKernel(double* w, double* r, const double* p, const double* Ap,
                                double alpha, int locNx, int locNy, int strideY)
{
    int i = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int j = blockIdx.x * blockDim.x + threadIdx.x + 1;
    if (i > locNx || j > locNy) return;
    int k = i * strideY + j;
    w[k] += alpha * p[k];
    r[k] -= alpha * Ap[k];
}
extern "C" void gpu_update_wr(double* w, double* r, const double* p, const double* Ap,
                               double alpha, int locNx, int locNy, int strideY) {
    PROF_START();
    dim3 block(16, 16);
    dim3 grid((locNy + block.x - 1) / block.x, (locNx + block.y - 1) / block.y);
    updateWRKernel<<<grid, block>>>(w, r, p, Ap, alpha, locNx, locNy, strideY);
    CUDA_CHECK(cudaGetLastError());
    PROF_STOP(g_tUpdateWR);
}

__global__ void updatePKernel(double* p, const double* z, double beta,
                               int locNx, int locNy, int strideY)
{
    int i = blockIdx.y * blockDim.y + threadIdx.y + 1;
    int j = blockIdx.x * blockDim.x + threadIdx.x + 1;
    if (i > locNx || j > locNy) return;
    int k = i * strideY + j;
    p[k] = z[k] + beta * p[k];
}
extern "C" void gpu_update_p(double* p, const double* z, double beta,
                              int locNx, int locNy, int strideY) {
    PROF_START();
    dim3 block(16, 16);
    dim3 grid((locNy + block.x - 1) / block.x, (locNx + block.y - 1) / block.y);
    updatePKernel<<<grid, block>>>(p, z, beta, locNx, locNy, strideY);
    CUDA_CHECK(cudaGetLastError());
    PROF_STOP(g_tUpdateP);
}

extern "C" void gpu_copy_d2d(double* dst, const double* src, size_t count) {
    CUDA_CHECK(cudaMemcpy(dst, src, count * sizeof(double), cudaMemcpyDeviceToDevice));
}

extern "C" void gpu_row_d2h(double* hostBuf, const double* devArr,
                             int rowIndex, int count, int strideY) {
    const double* src = devArr + (size_t)rowIndex * strideY + 1;
    CUDA_CHECK(cudaMemcpy(hostBuf, src, count * sizeof(double), cudaMemcpyDeviceToHost));
}
extern "C" void gpu_row_h2d(double* devArr, const double* hostBuf,
                             int rowIndex, int count, int strideY) {
    double* dst = devArr + (size_t)rowIndex * strideY + 1;
    CUDA_CHECK(cudaMemcpy(dst, hostBuf, count * sizeof(double), cudaMemcpyHostToDevice));
}
extern "C" void gpu_col_d2h(double* hostBuf, const double* devArr,
                             int colIndex, int count, int strideY) {
    const double* src = devArr + (size_t)1 * strideY + colIndex;
    CUDA_CHECK(cudaMemcpy2D(hostBuf, sizeof(double), src, strideY * sizeof(double),
                             sizeof(double), count, cudaMemcpyDeviceToHost));
}
extern "C" void gpu_col_h2d(double* devArr, const double* hostBuf,
                             int colIndex, int count, int strideY) {
    double* dst = devArr + (size_t)1 * strideY + colIndex;
    CUDA_CHECK(cudaMemcpy2D(dst, strideY * sizeof(double), hostBuf, sizeof(double),
                             sizeof(double), count, cudaMemcpyHostToDevice));
}

#ifdef PROFILE
extern "C" void gpu_get_timings(double* tApplyA, double* tScalar, double* tPrecond,
                                 double* tSub, double* tUpdateWR, double* tUpdateP,
                                 double* tH2D, double* tD2H) {
    *tApplyA = g_tApplyA; *tScalar = g_tScalar; *tPrecond = g_tPrecond;
    *tSub = g_tSub; *tUpdateWR = g_tUpdateWR; *tUpdateP = g_tUpdateP;
    *tH2D = g_tH2D; *tD2H = g_tD2H;
}
#endif