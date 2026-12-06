CXX      ?= g++
CXXFLAGS ?= -O3 -march=native -fopenmp -std=c++17 -Wall -Wextra
SRC      := src/graph.cpp src/gen.cpp src/prio.cpp src/checker.cpp src/v1_seq.cpp src/v2_naive.cpp src/v3_tas.cpp src/v4_atomic.cpp src/vhybrid.cpp
HDR      := $(wildcard src/*.hpp)

all: mis test_small test_loader convert

mis: src/main.cpp $(SRC) $(HDR)
	$(CXX) $(CXXFLAGS) src/main.cpp $(SRC) -o mis

test_small: tests/test_small.cpp $(SRC) $(HDR)
	$(CXX) $(CXXFLAGS) -Isrc tests/test_small.cpp $(SRC) -o test_small

# ThreadSanitizer build (libgomp can give false positives, see proposal 5.1)
convert: src/convert.cpp $(SRC) $(HDR)
	$(CXX) $(CXXFLAGS) src/convert.cpp $(SRC) -o convert

test_loader: tests/test_loader.cpp $(SRC) $(HDR)
	$(CXX) $(CXXFLAGS) -Isrc tests/test_loader.cpp $(SRC) -o test_loader

tsan: tests/test_small.cpp $(SRC) $(HDR)
	$(CXX) -O1 -g -fopenmp -std=c++17 -mavx2 -fsanitize=thread -Isrc tests/test_small.cpp $(SRC) -o test_tsan

check: test_small test_loader
	./test_loader
	./test_small

clean:
	rm -f mis test_small test_loader convert test_tsan
