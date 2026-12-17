CXX ?= clang++
CXXFLAGS ?= -std=c++20 -O2 -Wall -Wextra -fobjc-arc

probe: probe.mm probe.metal.h
	$(CXX) $(CXXFLAGS) $< -framework Metal -framework Foundation -framework IOKit -o $@

clean:
	rm -f probe

.PHONY: clean
