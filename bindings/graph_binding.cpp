#include "memory_graph/hebbian.hpp"
#include "memory_graph/memory_graph.hpp"
#include "nlohmann/json.hpp"
#include <pybind11/cast.h>
#include <pybind11/detail/common.h>
#include <pybind11/pybind11.h>
#include <pybind11/pytypes.h>
#include <pybind11/stl.h>
#include <string>

#include "types_caster.hpp"

using std::make_unique;

namespace py = pybind11;

// --- Hebbian Bindings ---
void init_hebbian(py::module_ &m) {
  py::class_<memory_graph::HebbianConfig>(m, "HebbianConfig")
      .def(py::init<>())
      .def_readwrite("learning_rate",
                     &memory_graph::HebbianConfig::learning_rate)
      .def_readwrite("decay_rate", &memory_graph::HebbianConfig::decay_rate)
      .def_readwrite("activation_tau",
                     &memory_graph::HebbianConfig::activation_tau)
      .def_readwrite("wiring_threshold",
                     &memory_graph::HebbianConfig::wiring_threshold)
      .def_readwrite("prune_threshold",
                     &memory_graph::HebbianConfig::prune_threshold)
      .def_readwrite("max_weight", &memory_graph::HebbianConfig::max_weight)
      .def_readwrite("spreading_gamma",
                     &memory_graph::HebbianConfig::spreading_gamma)
      .def_readwrite("auto_prune", &memory_graph::HebbianConfig::auto_prune)
      .def_readwrite("auto_assembly",
                     &memory_graph::HebbianConfig::auto_assembly)
      .def_readwrite("assembly_threshold",
                     &memory_graph::HebbianConfig::assembly_threshold)
      .def_readwrite("initial_edge_weight",
                     &memory_graph::HebbianConfig::initial_edge_weight)
      .def_readwrite("degree_cap", &memory_graph::HebbianConfig::degree_cap);

  py::class_<memory_graph::ActivationResult>(m, "ActivationResult")
      .def_readonly("frontier", &memory_graph::ActivationResult::frontier)
      // FIX 1: Removed potentiated_edges as it is not a member of
      // ActivationResult in your header
      .def_readonly("tick", &memory_graph::ActivationResult::tick);

  py::class_<memory_graph::HebbianEngine>(m, "HebbianEngine")
      .def("config", &memory_graph::HebbianEngine::config,
           py::return_value_policy::reference)
      .def("set_config", &memory_graph::HebbianEngine::setConfig)
      .def("fire", &memory_graph::HebbianEngine::fire, py::arg("node_id"),
           py::arg("level") = 1.0f)
      .def("fire_all", &memory_graph::HebbianEngine::fireAll,
           py::arg("node_ids"), py::arg("level") = 1.0f)
      .def("potentiate", &memory_graph::HebbianEngine::potentiate)
      .def("decay", &memory_graph::HebbianEngine::decay, py::arg("ticks") = 1)
      .def("activate", &memory_graph::HebbianEngine::activate, py::arg("seeds"),
           py::arg("k") = 10, py::arg("max_depth") = 3)
      .def("consolidate", &memory_graph::HebbianEngine::consolidate)
      .def("get_activation", &memory_graph::HebbianEngine::getActivation,
           py::arg("node_id"))
      .def("get_activations", &memory_graph::HebbianEngine::getActivations,
           py::return_value_policy::reference)
      .def("get_coactivation_count",
           &memory_graph::HebbianEngine::getCoactivationCount, py::arg("a"),
           py::arg("b"))
      .def("get_tick", &memory_graph::HebbianEngine::getTick)
      .def("get_effective_weight",
           &memory_graph::HebbianEngine::getEffectiveWeight, py::arg("edge_id"))
      .def("reset_transient", &memory_graph::HebbianEngine::resetTransient)
      .def("reset_all", &memory_graph::HebbianEngine::resetAll)
      .def("to_hebbian_json", &memory_graph::HebbianEngine::toHebbianJson)
      .def("from_hebbian_json", &memory_graph::HebbianEngine::fromHebbianJson);
}

// --- MemoryGraph Bindings ---
void init_memory_graph(py::module_ &m) {
  py::enum_<memory_graph::GraphMode>(m, "GraphMode")
      .value("KNOWLEDGE", memory_graph::GraphMode::KNOWLEDGE)
      .value("SYMBOLIC", memory_graph::GraphMode::SYMBOLIC)
      .export_values();

  py::class_<memory_graph::MemoryGraph>(m, "MemoryGraph")
      .def(py::init([](const nlohmann::json &metadata) {
             nlohmann::json meta =
                 metadata.is_null() ? nlohmann::json::object() : metadata;
             return make_unique<memory_graph::MemoryGraph>(meta);
           }),
           py::arg("metadata") = py::none()) // Use py::none()

      // ... rest of the bindings remain the same ...

      // Mode management
      .def("get_mode", &memory_graph::MemoryGraph::getMode)
      .def("set_mode", &memory_graph::MemoryGraph::setMode)

      // Node operations
      .def("add_node", &memory_graph::MemoryGraph::addNode)
      .def("has_node", &memory_graph::MemoryGraph::hasNode)
      .def("get_node", &memory_graph::MemoryGraph::getNode,
           py::return_value_policy::reference_internal)
      .def("remove_node", &memory_graph::MemoryGraph::removeNode)
      .def("get_nodes", &memory_graph::MemoryGraph::getNodes)

      // Edge operations
      .def("add_edge", &memory_graph::MemoryGraph::addEdge)
      .def("add_group_edge", &memory_graph::MemoryGraph::addGroupEdge)
      .def("has_edge", &memory_graph::MemoryGraph::hasEdge)
      .def("get_edge", &memory_graph::MemoryGraph::getEdge,
           py::return_value_policy::reference_internal)
      .def("remove_edge", &memory_graph::MemoryGraph::removeEdge)
      .def("get_edges", &memory_graph::MemoryGraph::getEdges)
      .def("get_group_edges", &memory_graph::MemoryGraph::getGroupEdges)
      .def("get_group_members", &memory_graph::MemoryGraph::getGroupMembers)

      // Traversal
      .def("get_neighbors", &memory_graph::MemoryGraph::getNeighbors)
      .def("query", &memory_graph::MemoryGraph::query, py::arg("node_id"),
           py::arg("max_depth"), py::arg("min_weight") = 0.0f)

      // Hebbian integration
      .def("attach_hebbian", &memory_graph::MemoryGraph::attachHebbian,
           py::arg("config") = memory_graph::HebbianConfig{})
      .def("detach_hebbian", &memory_graph::MemoryGraph::detachHebbian)
      .def("has_hebbian", &memory_graph::MemoryGraph::hasHebbian)
      // FIX 2: Explicitly cast the overloaded hebbian() method to the non-const
      // version
      .def("hebbian",
           static_cast<memory_graph::HebbianEngine &(
               memory_graph::MemoryGraph::*)()>(
               &memory_graph::MemoryGraph::hebbian),
           py::return_value_policy::reference_internal)
      .def("learn", &memory_graph::MemoryGraph::learn, py::arg("fired_nodes"))
      .def("activate", &memory_graph::MemoryGraph::activate, py::arg("seed"),
           py::arg("k") = 10, py::arg("max_depth") = 3)

      // Serialization & Metadata
      .def("to_json", &memory_graph::MemoryGraph::toJson)
      .def_static("from_json", &memory_graph::MemoryGraph::fromJson)
      .def("get_metadata", &memory_graph::MemoryGraph::getMetadata)
      .def("set_metadata", &memory_graph::MemoryGraph::setMetadata)
      .def("update_metadata", &memory_graph::MemoryGraph::updateMetadata)

      // Magic methods
      .def("__len__",
           [](const memory_graph::MemoryGraph &graph) {
             return graph.getNodes().size();
           })
      .def("__repr__", [](const memory_graph::MemoryGraph &graph) {
        return "<MemoryGraph nodes=" + std::to_string(graph.getNodes().size()) +
               " edges=" + std::to_string(graph.getEdges().size()) + " mode=" +
               (graph.getMode() == memory_graph::GraphMode::SYMBOLIC
                    ? "SYMBOLIC"
                    : "KNOWLEDGE") +
               ">";
      });
}
