CUTLASS_DIR=/sgl-workspace/3rdparty/cutlass/
CXX=nvcc
BUILD_DIR=build
APP_NAME=streamk
NVSHMEM_INCLUDE=/sgl-workspace/nvshmem/install/include
NVSHMEM_LIB=/sgl-workspace/nvshmem/install/lib
APP=${BUILD_DIR}/${APP_NAME}

CXXFLAGS=-std=c++17 -Xptxas=--verbose -O3 -rdc=true -Xcompiler=-Wno-psabi -Xcompiler=-fno-strict-aliasing -I${CUTLASS_DIR}/include -I${CUTLASS_DIR}/examples/common -I${CUTLASS_DIR}/tools/util/include -I${NVSHMEM_INCLUDE} --expt-relaxed-constexpr -gencode arch=compute_90a,code=sm_90a -DCUTE_SM90_EXTENDED_MMA_SHAPES_ENABLED -DNDEBUG -lineinfo -L${NVSHMEM_LIB} -lnvshmem_host -lnvshmem_device

LDFLAGS=

LDLIBS=-lcuda

OBJECTS = ${BUILD_DIR}/streamk.o

.SUFFIXES: .o .cu

default: $(BUILD_DIR) $(APP)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(APP): $(OBJECTS)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ $(OBJECTS) $(LDLIBS)

$(BUILD_DIR)/%.o: %.cu | $(BUILD_DIR)
	$(CXX) -c $(CXXFLAGS) -o "$@" $<

clean: 
	rm -rf $(BUILD_DIR)
