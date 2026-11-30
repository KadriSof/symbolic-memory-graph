# MemoryGraph

MemoryGraph is a C++17 graph library for representing symbolic, structured memory for LLM agents, with pybind11 bindings and Python utilities for querying and formatting graph context. It supports nodes, symmetric and asymmetric edges, group relationships, traversal, subgraph extraction, metadata, JSON/binary serialization, incremental deltas, and token-aware LLM representations.

The project has two layers:

- **C++ core:** graph storage, adjacency caching, traversal, serialization, and utilities.
- **Python package:** native bindings to the C++ core plus traversal, representation, and serialization helpers.

## Table of Contents

- [Requirements](#requirements)
- [Features](#features)
- [Architecture](#architecture)
- [Quick Start](#quick-start)
  - [Setup](#setup)
  - [One-Command Setup](#one-command-setup)
- [C++ Usage](#c++-usage)
- [Python Usage](#python-usage)
- [Graph Model](#graph-model)
- [Traversal and Query Utilities](#traversal-and-query-utilities)
- [LLM Context Formats](#llm-context-formats)
- [Serialization](#serialization)
- [Python Memory Agent Package](#python-memory-agent-package)
- [Build and Test Commands](#build-and-test-commands)
- [Project Structure](#project-structure)
- [CI/CD](#cicd)
- [Troubleshooting](#troubleshooting)
- [Contributing](#contributing)
- [License](#license)

## Requirements

- CMake 3.15+
- Python 3.12+
- [uv](https://docs.astral.sh/uv/) (Python package manager)
- C++17 compiler
- Git (for submodules)
- Zlib development headers
- GoogleTest (downloaded automatically by CMake)

On Debian/Ubuntu:

```bash
sudo apt-get update
sudo apt-get install -y cmake build-essential git zlib1g-dev
```

## Features

- Add, remove, inspect, and query nodes and edges.
- Store arbitrary JSON metadata on graphs, nodes, and edges.
- Represent bidirectional symmetric relationships.
- Represent directed asymmetric relationships.
- Create group edges that connect multiple nodes as a clique.
- Cache an adjacency list and invalidate it after graph changes.
- Run BFS, DFS, shortest-path, and all-path searches.
- Detect cycles and topologically sort directed acyclic graphs.
- Extract radius-based or predicate-based subgraphs.
- Filter nodes and edges by confidence or relationship weight.
- Generate linearized, triples, JSON, Cypher-like, narrative, relevance-ranked, hierarchical, or subgraph context for LLMs.
- Serialize graphs to JSON or versioned binary data.
- Compute and apply graph deltas for incremental synchronization.
- Compress binary graph data with ZLIB or other supported options.

## Architecture

```text
include/memory_graph/       Public C++ headers
src/memory_graph/           C++ implementation
bindings/                   pybind11 Python bindings
python/src/memory_graph/    Python package and native extension helpers
python/src/memory_agent/    Optional LLM agent implementations
examples/                   C++ examples
tests/                      C++ GoogleTest suite
python/tests/               Python pytest suite
third_party/nlohmann/       Vendored JSON header
bindings/pybind11/          pybind11 submodule
```

The core is built as a static C++ library named `memory_graph`. Python bindings build `memory_graph_core`, link it with the core library, and copy the platform-native module into `python/src/memory_graph/`.

## Quick Start

### Setup

```bash
# Full setup with tests
./setup.sh --ctest --pytest

# Clean rebuild with verbose output
./setup.sh --clean --verbose --ctest --pytest

# Run only C++ tests with filter
./setup.sh --ctest --test-filter MemoryGraphTest.*

# Run only Python tests
./setup.sh --pytest

# Fast rebuild (skip venv, run tests)
./setup.sh --skip-venv --ctest --pytest

# Just build (skip tests)
./setup.sh --skip-tests
```

Available setup options:

| Option | Purpose |
| --- | --- |
| `--skip-submodules` | Do not initialize Git submodules |
| `--skip-venv` | Reuse the existing Python environment |
| `--skip-build` | Skip the C++ build |
| `--skip-tests` | Skip C++ and Python tests |
| `--clean` | Delete and recreate the build directory |
| `--ctest` | Run C++ tests |
| `--pytest` | Run Python tests |
| `--test-filter PATTERN` | Filter C++ or Python tests |
| `--verbose` | Print verbose CMake/build output |

### One-Command Setup

```bash
git clone --recursive https://github.com/KadriSof/symbolic-memory-graph.git
cd symbolic-memory-graph
./setup.sh
```

The setup script initializes submodules, creates `python/.venv` with Python 3.12, installs the Python package in editable mode, builds the C++ core and bindings, and verifies that the native module imports.

Activate the environment afterward:

```bash
source python/.venv/bin/activate
```

## C++ Usage

### Create a graph

```cpp
#include "memory_graph/memory_graph.hpp"
#include "memory_graph/node.hpp"
#include "memory_graph/edge.hpp"
#include <nlohmann/json.hpp>

using memory_graph::AsymmetricConnections;
using memory_graph::Edge;
using memory_graph::EdgeType;
using memory_graph::MemoryGraph;
using memory_graph::Node;
using memory_graph::SymmetricConnections;
using json = nlohmann::json;

MemoryGraph graph(json{{"name", "Agent Memory"}});

graph.addNode(Node("geralt", "Geralt of Rivia",
                   json{{"type", "witcher"}, {"confidence", 0.95}}));
graph.addNode(Node("yennefer", "Yennefer of Vengerberg",
                   json{{"type", "sorceress"}, {"confidence", 0.90}}));

SymmetricConnections crew{"geralt", "yennefer"};
graph.addEdge(Edge("friends", "friends", EdgeType::SYMMETRIC,
                   crew, 0.85f));

AsymmetricConnections mentor{"yennefer", "geralt"};
graph.addEdge(Edge("trained_by", "trained_by", EdgeType::ASYMMETRIC,
                   mentor, 0.95f));
```

### Create a group edge

```cpp
std::unordered_set<std::string> members{
    "geralt", "vesemir", "lambert", "eskel", "ciri"};

graph.addGroupEdge("wolf_brotherhood", "witcher_brother",
                   members, 1.0f,
                   json{{"school", "Wolf"}});
```

A pairwise symmetric edge joins one node pair bidirectionally. A group edge requires at least two existing nodes and creates symmetric connections among all members.

### Traversal

```cpp
#include "memory_graph/utils/traversal.hpp"

using memory_graph::utils;

auto breadthFirst = bfs(graph, "geralt", 2);
auto depthFirst = dfs(graph, "geralt", 2);
auto path = shortestPath(graph, "geralt", "yennefer");
auto allPaths = findAllPaths(graph, "geralt", "yennefer", 4);

bool cycleDetected = hasCycle(graph);
bool reachable = isConnected(graph, "geralt");

MemoryGraph nearby = subgraph(graph, "geralt", 2);
```

Symmetric edges are followed bidirectionally. Asymmetric edges are followed from source to target.

### JSON serialization

```cpp
nlohmann::json data = graph.toJson();
MemoryGraph restored = MemoryGraph::fromJson(data);
```

## Python Usage

After building the bindings:

```python
from memory_graph import MemoryGraph, Node, Edge, EdgeType, GraphRepresentation

graph = MemoryGraph({"name": "Agent Memory"})

graph.add_node(Node("geralt", "Geralt of Rivia", {
    "type": "witcher",
    "confidence": 0.95,
}))
graph.add_node(Node("yennefer", "Yennefer of Vengerberg", {
    "type": "sorceress",
    "confidence": 0.90,
}))

graph.add_edge(Edge(
    "loves",
    "loves",
    EdgeType.ASYMMETRIC,
    ("geralt", "yennefer"),
    weight=0.95,
))

print(len(graph))
print(graph.get_neighbors("geralt"))
print(GraphRepresentation.to_llm_context(graph, format="linearized"))
```

The native module also exposes traversal functions:

```python
from memory_graph.memory_graph_core import bfs, dfs, shortest_path, subgraph

visited = bfs(graph, "geralt", max_depth=2)
path = shortest_path(graph, "geralt", "yennefer")
local = subgraph(graph, "geralt", radius=1)
```

## Graph Model

### Nodes

A node contains:

- A unique string ID.
- A human-readable label.
- Optional JSON metadata.
- Compatibility connection information maintained for serialization.

The graph itself owns relationships through edges and a cached adjacency list.

### Edges

An edge contains:

- A unique ID.
- A label or predicate.
- `SYMMETRIC` or `ASYMMETRIC` directionality.
- A pair or set of node IDs.
- A float weight from `0.0` to `1.0`.
- Optional JSON metadata.

Invalid weights, missing nodes, duplicate IDs, and malformed connections raise custom exceptions or standard invalid-argument exceptions.

### Symmetric edges

```python
graph.add_edge(Edge(
    "crew",
    "crew_member",
    EdgeType.SYMMETRIC,
    {"luffy", "zoro"},
    weight=1.0,
))
```

Symmetric edges create bidirectional neighbors.

### Asymmetric edges

```python
graph.add_edge(Edge(
    "luffy_shanks",
    "inspired_by",
    EdgeType.ASYMMETRIC,
    ("luffy", "shanks"),
    weight=0.95,
))
```

Asymmetric edges create directed source-to-target relationships.

### Group edges

```python
graph.add_group_edge(
    "wolf_school",
    "witcher_brother",
    {"geralt", "vesemir", "lambert", "eskel"},
    weight=1.0,
    metadata={"school": "Wolf"},
)
```

Group edges are symmetric and represented as a clique: every member is connected to every other member.

## Traversal and Query Utilities

The C++ and Python APIs expose:

- `bfs(graph, start, max_depth=-1)`
- `dfs(graph, start, max_depth=-1)`
- `shortest_path(graph, from, to)`
- `find_all_paths(graph, from, to, max_depth=-1)`
- `has_cycle(graph)`
- `topological_sort(graph)`
- `is_connected(graph, start)`
- `subgraph(graph, center, radius, include_edges=True)`
- `subgraph_by_predicate(graph, predicate, include_neighbors=False)`
- `find_nodes_by_label(graph, label)`
- `find_nodes_by_metadata(graph, key, value)`
- `get_context_window(graph, center, max_tokens=4096, min_relevance=0.5)`

Python helpers include confidence-filtered subgraphs, entity lookup by type, shortest paths with edge details, and community discovery:

```python
from memory_graph.core.traversal import (
    find_entities_by_type,
    get_confidence_filtered_subgraph,
    find_shortest_path_with_details,
    find_communities,
)

witchers = find_entities_by_type(graph, "witcher")
reliable = get_confidence_filtered_subgraph(
    graph,
    center="geralt",
    radius=2,
    min_confidence=0.90,
    min_weight=0.50,
)
```

## LLM Context Formats

`GraphRepresentation.to_llm_context()` provides a unified formatting interface:

```python
from memory_graph import GraphRepresentation

text = GraphRepresentation.to_llm_context(
    graph,
    format="linearized",
    max_nodes=50,
    max_edges=100,
    include_metadata=True,
)
```

Available formats:

| Format | Description |
| --- | --- |
| `linearized` | Compact node and relationship text optimized for context windows |
| `triples` | Subject-predicate-object triples |
| `json` | Structured JSON graph representation |
| `cypher` | Cypher-like node and relationship statements |
| `narrative` | Natural-language description |
| `relevance` | Query-ranked context using labels and confidence |
| `hierarchical` | Nodes grouped by metadata type |
| `subgraph` | Context centered on a selected node |

Additional limits include `min_confidence`, `min_weight`, `query`, `center_node`, and `max_tokens`. Representations summarize large symmetric and group relationships to avoid token explosion.

## Serialization

### JSON

Every graph, node, and edge provides JSON round-trip operations:

```python
payload = graph.to_json()
restored = MemoryGraph.from_json(payload)
```

C++ equivalents are `toJson()` and `MemoryGraph::fromJson()`.

### Binary files

`GraphSerializer` saves versioned, optionally ZLIB-compressed graph files:

```python
from memory_graph.core.serialization import GraphSerializer

GraphSerializer.save_to_file(graph, "memory.graph", compress=True)
restored = GraphSerializer.load_from_file("memory.graph")

binary_data = GraphSerializer.to_binary(graph, compress=True)
restored = GraphSerializer.from_binary(binary_data)
```

Binary serialization options include metadata, nodes, edges, compression mode, and format version. Native utilities also support deltas:

```python
delta = GraphSerializer.compute_delta(before, after)
GraphSerializer.apply_delta(graph, delta)
```

## Python Memory Agent Package

The `memory_agent` package contains higher-level agent code alongside the graph library:

- Base agent abstractions.
- ReAct agent and parser components.
- Cogito agent state, memory, orchestration, prompts, and schemas.
- Groq, OpenRouter, llama.cpp, and summarization adapters.
- An `agent` console script installed by the Python package.

```bash
uv run agent
```

The selected LLM backend may require API credentials or local model configuration.

## Build and Test Commands

### C++ build

```bash
mkdir -p build
cd build
cmake -DBUILD_PYTHON_BINDINGS=OFF ..
cmake --build . --parallel
ctest --output-on-failure
```

To include Python bindings:

```bash
source python/.venv/bin/activate
mkdir -p build
cd build
cmake -DBUILD_PYTHON_BINDINGS=ON \
      -DPython_EXECUTABLE="$(cd ../python && pwd)/.venv/bin/python" \
      -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
      ..
cmake --build . --target memory_graph_core
```

### C++ tests

```bash
cd build
ctest --output-on-failure
./bin/test_memory_graph
./bin/test_memory_graph --gtest_filter='MemoryGraphTest.*'
```

### Python tests

```bash
cd python
source .venv/bin/activate
uv run pytest tests/ -v
```

### Format and lint

```bash
just format
just lint
just test-all
```

Python formatting and type checking:

```bash
cd python
source .venv/bin/activate
black --check src/
pyright src/
```

C++ formatting:

```bash
clang-format -i include/**/*.hpp src/**/*.cpp bindings/**/*.cpp bindings/**/*.hpp
```

## Project Structure

```text
.github/workflows/          GitHub Actions CI
bindings/                   pybind11 module and C++ bindings
examples/                   simple graph and traversal examples
include/memory_graph/       public C++ headers
python/src/memory_graph/    Python graph package and C++ extension
python/src/memory_agent/    LLM agent package
python/tests/               pytest suite
src/memory_graph/           C++ implementation
tests/                      GoogleTest suite
third_party/nlohmann/       nlohmann_json header library
setup.sh                    setup/build/test driver
rebuild_bindings.sh         binding rebuild helper
justfile                    convenience development commands
CMakeLists.txt              top-level CMake configuration
```

## CI/CD

GitHub Actions builds and tests:

- C++ with GCC and Clang.
- Python bindings on Python 3.12 and 3.13.
- C++ tests through CTest.
- Python formatting with Black.
- C++ formatting with clang-format.
- Python types with Pyright.

The workflow is in `.github/workflows/ci.yml`.

## Troubleshooting

### Native module cannot be imported

Build the `memory_graph_core` target and confirm a native module exists in `python/src/memory_graph/`:

```bash
./setup.sh --clean --ctest --pytest
```

Rebuild only the native module after CMake has been configured:

```bash
./rebuild_bindings.sh
```

### pybind11 submodule is missing

```bash
git submodule update --init --recursive
```

Or clone recursively:

```bash
git clone --recursive https://github.com/KadriSof/symbolic-memory-graph.git
```

### Python ABI mismatch

Build the native module with the same interpreter used to run Python:

```bash
cd build
cmake -DPython_EXECUTABLE="$(realpath ../python/.venv/bin/python)" \
      -DBUILD_PYTHON_BINDINGS=ON ..
cmake --build . --target memory_graph_core
```

### Zlib or compiler not found

Install the native toolchain and Zlib development package for your platform, then rerun setup.

### Tests or submodules fail in a restricted network environment

CMake may download GoogleTest and Git submodules on first configuration. Ensure GitHub access or initialize vendored dependencies explicitly before building.

## Contributing

1. Fork the repository and create a feature branch.
2. Keep C++ APIs C++17-compatible.
3. Add or update GoogleTest coverage for C++ behavior.
4. Add or update pytest coverage for Python bindings and helpers.
5. Run formatting and relevant test suites.
6. Open a pull request with a clear description and reproduction steps.

Useful commands:

```bash
./setup.sh --clean --verbose --ctest --pytest
just test-all
just lint
just format
```

## License

A repository license was not identified in the available project metadata. Confirm the intended license with the repository owner before reuse or distribution.
