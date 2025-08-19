CXX = g++
CXXFLAGS = -Iinc -fopenmp -mavx
LDFLAGS = -fopenmp

SRC = src/main.cpp \
      src/Masks.cpp \
      src/Adapt.cpp \
	  src/Conv.cpp \
	  
OBJ = $(SRC:.cpp=.o)
TARGET = ParallelConv

all: $(TARGET)

$(TARGET): $(OBJ)
	$(CXX) $(OBJ) $(LDFLAGS) -o $(TARGET)

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f $(OBJ) $(TARGET)
