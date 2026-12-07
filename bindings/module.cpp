#include <pybind11/detail/common.h>
#include <pybind11/pybind11.h>
#include <pybind11/pytypes.h>

namespace py = pybind11;

// Forward declarations only - DO NOT define these functions here
void init_node(py::module_ &m);
void init_edge_types(py::module_ &m);
void init_connections_types(py::module_ &m);
void init_edge(py::module_ &m);
void init_hebbian(py::module_ &m);
void init_memory_graph(py::module_ &m);
void init_exceptions(py::module_ &m);
void init_traversal(py::module_ &m);
void init_serialization(py::module_ &m);

PYBIND11_MODULE(memory_graph_core, m) {
#ifdef VERSION_INFO
  m.attr("__version__") = py::str(VERSION_INFO);
#else
  m.attr("__version__") = py::str("unknown");
#endif

  m.doc() = "MemoryGraph - C++ bindings for Python";

  // Initialize all components
  init_exceptions(m);
  init_edge_types(m);
  init_connections_types(m);
  init_node(m);
  init_edge(m);
  init_hebbian(m);
  init_memory_graph(m);
  init_traversal(m);
  init_serialization(m);
}
