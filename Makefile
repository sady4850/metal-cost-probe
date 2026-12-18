CXX ?= clang++
CXXFLAGS ?= -std=c++20 -O2 -Wall -Wextra -fobjc-arc

probe: probe.mm src/*.h src/kernels/*.h
	$(CXX) $(CXXFLAGS) $< -framework Metal -framework Foundation -framework IOKit -lIOReport -o $@

clean:
	rm -f probe

.PHONY: clean
