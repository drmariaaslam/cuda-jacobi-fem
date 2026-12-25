# Build the three GPU Jacobi solver variants (cyclic / block / nochunk row distribution).
#   make                 # builds bin/jacobi_cyclic bin/jacobi_block bin/jacobi_nochunk
#   make SM=75           # target another GPU architecture (default: 61 = Pascal, GTX 10xx)
#   make docker          # build inside the nvidia/cuda container (no local toolkit needed)

NVCC     ?= nvcc
SM       ?= 61
CXXFLAGS ?= -O3
NVFLAGS  := -std=c++14 $(CXXFLAGS) -arch=sm_$(SM) -rdc=true \
            -Xcompiler -fopenmp -Iinclude -Isrc/fem -w
LDLIBS   := -lgomp

FEM_SRC  := $(wildcard src/fem/*.cpp)
FEM_HDR  := $(wildcard src/fem/*.h) include/cuda_check.h
VARIANTS := cyclic block nochunk
BINS     := $(addprefix bin/jacobi_,$(VARIANTS))

CUDA_IMAGE ?= nvidia/cuda:12.6.3-devel-ubuntu24.04

.PHONY: all clean docker
all: $(BINS)

.SECONDEXPANSION:
bin/jacobi_%: src/solvers/%/kernel.cu $$(wildcard src/solvers/%/*.cuh) $(FEM_SRC) $(FEM_HDR)
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) -Isrc/solvers/$* $< $(FEM_SRC) -o $@ $(LDLIBS)

docker:
	docker run --rm -u $$(id -u):$$(id -g) -v "$(CURDIR)":/src -w /src $(CUDA_IMAGE) \
		make SM=$(SM) NVCC=nvcc

clean:
	$(RM) -r bin
	$(RM) results.csv
