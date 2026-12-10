#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
        exit(1); \
    } \
} while (0)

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
    double* ptr = nullptr;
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
    CUDA_CHECK(cudaMemcpy(dst, src, count * sizeof(double), cudaMemcpyHostToDevice));
}

void gpu_copy_d2h(double* dst, const double* src, size_t count) {
    CUDA_CHECK(cudaMemcpy(dst, src, count * sizeof(double), cudaMemcpyDeviceToHost));
}

} // extern "C"