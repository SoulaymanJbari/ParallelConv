CXX = g++
NVCC = nvcc

CXXFLAGS = -O3 -Iinc -fopenmp -mavx
NVCCFLAGS = -O3 -Iinc
LDFLAGS = -fopenmp -L/usr/local/cuda/lib64 -lcudart

SRC_CPP = src/common/main.cpp \
      	src/common/Masks.cpp \
		src/common/img_impl.cpp \
		src/common/Verif.cpp \
		src/CPU/Adapt.cpp \
	  	src/CPU/Conv_CPU.cpp \
		src/CPU/CPU_Test.cpp


SRC_CU = src/GPU/Conv_GPU.cu \
		src/GPU/GPU_Test.cu	
	  
OBJ_CPP = $(SRC_CPP:.cpp=.o)
OBJ_CU = $(SRC_CU:.cu=.o)

OBJ = $(OBJ_CPP) $(OBJ_CU)

TARGET = ParallelConv

all: $(TARGET)

$(TARGET): $(OBJ)
	$(CXX) $(OBJ) $(LDFLAGS) -o $(TARGET)

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

%.o: %.cu
	$(NVCC) $(NVCCFLAGS) -arch=sm_86 -c $< -o $@


clean:
	rm -f $(OBJ) $(TARGET)
