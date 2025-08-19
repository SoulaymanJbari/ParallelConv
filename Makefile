CXX = g++
CXXFLAGS = -Iinc

SRC = src/main.cpp \
      src/Masks.cpp \
      src/Adapt.cpp \
	  src/ConvSeq.cpp \
	  
OBJ = $(SRC:.cpp=.o)
TARGET = ParallelConv

all: $(TARGET)

$(TARGET): $(OBJ)
	$(CXX) $(OBJ) -o $(TARGET)

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

clean:
	rm -f $(OBJ) $(TARGET)
