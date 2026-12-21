CXX ?= clang++
LLAMA_PRISM_DIR ?= $(CURDIR)/llama-prism
LLAMA_INC ?= $(LLAMA_PRISM_DIR)/include
GGML_INC ?= $(LLAMA_PRISM_DIR)/ggml/include

CXXFLAGS ?= -O2 -std=c++17 -I$(LLAMA_INC) -I$(GGML_INC)
LDFLAGS ?= -L$(LLAMA_PRISM_DIR) -Wl,-rpath,$(LLAMA_PRISM_DIR) -lllama -lggml -lggml-base

all: multi_probe

multi_probe: multi_probe.cpp native/math_worker.cpp
	$(CXX) $(CXXFLAGS) $< -o $@ $(LDFLAGS)

clean:
	rm -f multi_probe
