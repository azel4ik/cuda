ARCH       ?= sm_60
HOST_COMP  ?= mpicc
CUDA_HOME  ?= /usr/local/cuda

NVCC       = nvcc
NVCCFLAGS  = -arch=$(ARCH) -ccbin $(HOST_COMP) -O3
CXXFLAGS   = -O3 -std=c++11

# Если задан PROFILE, добавляем -DPROFILE в оба компилятора
ifdef PROFILE
NVCCFLAGS += -DPROFILE
CXXFLAGS  += -DPROFILE
endif

TARGET = solver_cuda

all: $(TARGET)

$(TARGET): main.o kernel.o
	$(HOST_COMP) main.o kernel.o -L$(CUDA_HOME)/lib64 -lcudart -lstdc++ -libmc++ -Wl,--rpath=/opt/ibm/xlC/16.1.1/lib -o $(TARGET)

main.o: main.cpp
	$(HOST_COMP) $(CXXFLAGS) -c main.cpp -o main.o

kernel.o: kernel.cu
	$(NVCC) $(NVCCFLAGS) -c kernel.cu -o kernel.o

clean:
	rm -f *.o $(TARGET)