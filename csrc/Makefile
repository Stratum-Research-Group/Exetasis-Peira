NVCC ?= nvcc
ARCH ?= sm_120
BUILD_DIR := ../build
TARGET := $(BUILD_DIR)/libfused_cayley_solve_d.so

# Strict IEEE float64 flags: no -use_fast_math, no -ftz=true
NVCC_FLAGS := -O3 -shared -Xcompiler -fPIC -arch=$(ARCH) -prec-div=true -prec-sqrt=true

.PHONY: all clean

all: $(TARGET)

$(TARGET): fused_cayley_solve_d.cu
	mkdir -p $(BUILD_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

clean:
	rm -f $(TARGET)
