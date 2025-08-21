CXX = g++
NVCC = nvcc

CXXFLAGS = -Iinc -fopenmp -mavx
LDFLAGS = -fopenmp -L/usr/local/cuda/lib64 -lcudart

SRC_CPP = src/main.cpp \
      src/Masks.cpp \
      src/Adapt.cpp \
	  src/Conv.cpp \

SRC_CU = src/convCuda.cu
	  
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
	$(NVCC) -c $< -o $@ -Wno-deprecated-gpu-targets


clean:
	rm -f $(OBJ) $(TARGET)
