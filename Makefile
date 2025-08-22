CXX = g++
NVCC = nvcc -O0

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
	$(NVCC) -arch=sm_86 -c $< -o $@


clean:
	rm -f $(OBJ) $(TARGET)
