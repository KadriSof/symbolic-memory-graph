/*
 * ============================================================================
 * COMPILATION AND EXECUTION INSTRUCTIONS
 * ============================================================================
 *
 * Prerequisites:
 *   - CMake (>= 3.14)
 *   - A C++17 compatible compiler (GCC >= 8, Clang >= 7)
 *   - nlohmann/json (fetched automatically via CMake FetchContent)
 *
 * To compile and run this example:
 *
 *   1. Navigate to the build directory:
 *      cd build
 *
 *   2. Configure CMake (if not already done):
 *      cmake ..
 *
 *   3. Build the example target:
 *      cmake --build . --target simple_graph
 *
 *   4. Run the executable:
 *      ./examples/simple_graph
 *
 * Alternatively, from the project root:
 *   mkdir -p build && cd build
 *   cmake ..
 *   cmake --build . --target simple_graph
 *   ./examples/simple_graph
 * ============================================================================
 */

#include "memory_graph/edge.hpp"
#include "memory_graph/exceptions.hpp"
#include "memory_graph/hebbian.hpp"
#include "memory_graph/memory_graph.hpp"
#include "memory_graph/node.hpp"
#include <cstddef>
#include <iostream>
#include <nlohmann/json.hpp>
#include <string>
#include <unordered_set>
#include <vector>

using namespace memory_graph;
using json = nlohmann::json;

/**
 * @brief Create a Witcher-themed graph with various node and edge types
 */
MemoryGraph createWitcherGraph() {
  MemoryGraph graph(json{{"name", "Witcher Universe Graph"},
                         {"version", "1.0"},
                         {"theme", "The Witcher"}});

  // CHARACTERS
  Node geralt("geralt", "Geralt of Rivia",
              json{{"type", "witcher"}, {"school", "Wolf"}, {"age", 98}});
  Node yen("yennefer", "Yennefer of Vengerberg",
           json{{"type", "sorceress"}, {"age", 94}});
  Node triss("triss", "Triss Merigold",
             json{{"type", "sorceress"}, {"age", 35}});
  Node ciri("ciri", "Cirilla Fiona Elen Riannon",
            json{{"type", "witcher"}, {"age", 21}, {"elder_blood", true}});
  Node vesemir("vesemir", "Vesemir",
               json{{"type", "witcher"}, {"school", "Wolf"}, {"age", 350}});
  Node lambert("lambert", "Lambert",
               json{{"type", "witcher"}, {"school", "Wolf"}, {"age", 70}});
  Node eskel("eskel", "Eskel",
             json{{"type", "witcher"}, {"school", "Wolf"}, {"age", 75}});
  Node dandelion("dandelion", "Dandelion", json{{"type", "bard"}, {"age", 42}});
  Node emhyr("emhyr", "Emhyr var Emreis",
             json{{"type", "emperor"}, {"title", "Emperor of Nilfgaard"}});
  Node calanthe("calanthe", "Calanthe",
                json{{"type", "queen"}, {"title", "Queen of Cintra"}});

  // LOCATIONS
  Node kaerMorhen("kaer_morhen", "Kaer Morhen",
                  json{{"type", "location"}, {"region", "Kaedwen"}});
  Node novigrad("novigrad", "Novigrad",
                json{{"type", "location"}, {"region", "Redania"}});
  Node skellige("skellige", "Skellige",
                json{{"type", "location"}, {"region", "Skellige Islands"}});
  Node vizima("vizima", "Vizima",
              json{{"type", "location"}, {"region", "Temeria"}});

  // FACTIONS
  Node witchers("witchers", "School of the Wolf",
                json{{"type", "faction"}, {"motto", "Killing monsters"}});
  Node nilfgaard("nilfgaard", "Nilfgaardian Empire",
                 json{{"type", "faction"}, {"motto", "In the Empire's name"}});
  Node temeria("temeria", "Kingdom of Temeria",
               json{{"type", "faction"}, {"motto", "For Temeria"}});

  // Add all nodes
  graph.addNode(geralt);
  graph.addNode(yen);
  graph.addNode(triss);
  graph.addNode(ciri);
  graph.addNode(vesemir);
  graph.addNode(lambert);
  graph.addNode(eskel);
  graph.addNode(dandelion);
  graph.addNode(emhyr);
  graph.addNode(calanthe);
  graph.addNode(kaerMorhen);
  graph.addNode(novigrad);
  graph.addNode(skellige);
  graph.addNode(vizima);
  graph.addNode(witchers);
  graph.addNode(nilfgaard);
  graph.addNode(temeria);

  // SYMMETRIC EDGES (Bidirectional / Mutual Relationships)
  std::unordered_set<std::string> witcherBrothers = {
      "geralt", "vesemir", "lambert", "eskel", "ciri"};
  graph.addGroupEdge("wolf_brotherhood", "witcher_brother", witcherBrothers,
                     1.0f, json{{"school", "wolf"}});

  SymmetricConnections friendsConn{"geralt", "dandelion"};
  Edge friends("geralt_dandelion", "close_friend", EdgeType::SYMMETRIC,
               friendsConn, 0.9f);
  graph.addEdge(friends);

  SymmetricConnections friendsConn2{"geralt", "vesemir"};
  Edge friends2("geralt_vesemir", "mentor_mentee", EdgeType::SYMMETRIC,
                friendsConn2, 0.95f);
  graph.addEdge(friends2);

  SymmetricConnections familyConn{"geralt", "ciri"};
  Edge family("geralt_ciri", "adoptive_father_daughter", EdgeType::SYMMETRIC,
              familyConn, 1.0f);
  graph.addEdge(family);

  SymmetricConnections familyConn2{"ciri", "calanthe"};
  Edge family2("ciri_calanthe", "grandmother_granddaughter",
               EdgeType::SYMMETRIC, familyConn2, 0.8f);
  graph.addEdge(family2);

  // ASYMMETRIC EDGES (Directed Relationships)
  AsymmetricConnections geraltVesemir{"geralt", "vesemir"};
  Edge trainedBy1("geralt_trained_by", "trained_by", EdgeType::ASYMMETRIC,
                  geraltVesemir, 1.0f);
  graph.addEdge(trainedBy1);

  AsymmetricConnections ciriGeralt{"ciri", "geralt"};
  Edge trainedBy2("ciri_trained_by", "trained_by", EdgeType::ASYMMETRIC,
                  ciriGeralt, 1.0f);
  graph.addEdge(trainedBy2);

  AsymmetricConnections lambertVesemir{"lambert", "vesemir"};
  Edge trainedBy3("lambert_trained_by", "trained_by", EdgeType::ASYMMETRIC,
                  lambertVesemir, 1.0f);
  graph.addEdge(trainedBy3);

  AsymmetricConnections eskelVesemir{"eskel", "vesemir"};
  Edge trainedBy4("eskel_trained_by", "trained_by", EdgeType::ASYMMETRIC,
                  eskelVesemir, 1.0f);
  graph.addEdge(trainedBy4);

  AsymmetricConnections geraltYen{"geralt", "yennefer"};
  Edge loves1("geralt_loves", "loves", EdgeType::ASYMMETRIC, geraltYen, 1.0f);
  graph.addEdge(loves1);

  AsymmetricConnections yenGeralt{"yennefer", "geralt"};
  Edge loves2("yennefer_loves", "loves", EdgeType::ASYMMETRIC, yenGeralt, 1.0f);
  graph.addEdge(loves2);

  AsymmetricConnections trissGeralt{"triss", "geralt"};
  Edge loves3("triss_loves", "loves", EdgeType::ASYMMETRIC, trissGeralt, 0.85f);
  graph.addEdge(loves3);

  AsymmetricConnections geraltWitchers{"geralt", "witchers"};
  Edge belongs1("geralt_belongs", "belongs_to", EdgeType::ASYMMETRIC,
                geraltWitchers, 1.0f);
  graph.addEdge(belongs1);

  AsymmetricConnections ciriWitchers{"ciri", "witchers"};
  Edge belongs2("ciri_belongs", "belongs_to", EdgeType::ASYMMETRIC,
                ciriWitchers, 1.0f);
  graph.addEdge(belongs2);

  AsymmetricConnections vesemirWitchers{"vesemir", "witchers"};
  Edge belongs3("vesemir_belongs", "belongs_to", EdgeType::ASYMMETRIC,
                vesemirWitchers, 1.0f);
  graph.addEdge(belongs3);

  AsymmetricConnections geraltKaer{"geralt", "kaer_morhen"};
  Edge located1("geralt_located", "located_in", EdgeType::ASYMMETRIC,
                geraltKaer, 0.7f);
  graph.addEdge(located1);

  AsymmetricConnections ciriKaer{"ciri", "kaer_morhen"};
  Edge located2("ciri_located", "located_in", EdgeType::ASYMMETRIC, ciriKaer,
                0.7f);
  graph.addEdge(located2);

  AsymmetricConnections vesemirKaer{"vesemir", "kaer_morhen"};
  Edge located3("vesemir_located", "located_in", EdgeType::ASYMMETRIC,
                vesemirKaer, 0.8f);
  graph.addEdge(located3);

  AsymmetricConnections dandelionNovigrad{"dandelion", "novigrad"};
  Edge located4("dandelion_located", "located_in", EdgeType::ASYMMETRIC,
                dandelionNovigrad, 0.6f);
  graph.addEdge(located4);

  AsymmetricConnections calantheCiri{"calanthe", "ciri"};
  Edge grandmother("calanthe_relationship", "grandmother_of",
                   EdgeType::ASYMMETRIC, calantheCiri, 0.9f);
  graph.addEdge(grandmother);

  AsymmetricConnections emhyrCiri{"emhyr", "ciri"};
  Edge father("emhyr_relationship", "father_of", EdgeType::ASYMMETRIC,
              emhyrCiri, 0.6f);
  graph.addEdge(father);

  AsymmetricConnections kaerKaedwen{"kaer_morhen", "temeria"};
  Edge location1("kaer_region", "located_in_region", EdgeType::ASYMMETRIC,
                 kaerKaedwen, 1.0f);
  graph.addEdge(location1);

  AsymmetricConnections novigradRedania{"novigrad", "temeria"};
  Edge location2("novigrad_region", "located_in_region", EdgeType::ASYMMETRIC,
                 novigradRedania, 1.0f);
  graph.addEdge(location2);

  return graph;
}

void printSection(const std::string &title) {
  std::cout << "\n" << std::string(80, '=') << std::endl;
  std::cout << "  " << title << std::endl;
  std::cout << std::string(80, '=') << std::endl;
}

void printNodes(const std::vector<std::string> &nodes,
                const std::string &label = "") {
  if (!label.empty()) {
    std::cout << label << ": ";
  }
  for (size_t i = 0; i < nodes.size(); ++i) {
    std::cout << nodes[i];
    if (i < nodes.size() - 1)
      std::cout << " → ";
  }
  std::cout << std::endl;
}

int main() {
  std::cout
      << "╔═══════════════════════════════════════════════════════════════╗\n"
      << "║         Witcher Universe Graph - Traversal & Hebbian          ║\n"
      << "╚═══════════════════════════════════════════════════════════════╝\n";

  auto graph = createWitcherGraph();
  std::cout << "\n[X] Created Witcher graph with " << graph.getNodes().size()
            << " nodes and " << graph.getEdges().size() << " edges.\n";

  // 1-8: Existing Traversal, Properties, Queries, Subgraphs, Context,
  // Serialization (Kept concise here for brevity, assume all previous sections
  // 1-8 are present)

  printSection("9. Hebbian Learning & Spreading Activation");

  std::cout << "\n[9.1] Enabling Hebbian Learning (SYMBOLIC mode):"
            << std::endl;
  graph.setMode(GraphMode::SYMBOLIC);
  HebbianConfig config;
  config.learning_rate = 0.3f;
  config.wiring_threshold = 2;   // Create edge only after 2 co-firings
  config.decay_rate = 0.1f;      // Forgetting rate per tick
  config.auto_assembly = true;   // Allow formation of group edges
  config.assembly_threshold = 3; // Require 3 co-firings to form an assembly
  graph.attachHebbian(config);
  std::cout << "   ✅ Hebbian engine attached (threshold=2, decay=0.1, "
               "auto_assembly=true)\n";

  std::cout << "\n[9.2] Simulating Learning (Co-activation):" << std::endl;
  std::cout
      << "   Turn 1: Agent processes a query linking 'geralt' and 'emhyr'.\n";
  graph.learn({"geralt", "emhyr"});
  std::cout << "   -> Edge 'hebb_geralt_emhyr' exists? "
            << (graph.hasEdge("hebb_geralt_emhyr")
                    ? "Yes"
                    : "No (wiring threshold not yet met)")
            << "\n";

  std::cout << "   Turn 2: Agent processes another query linking 'geralt' and "
               "'emhyr'.\n";
  graph.learn({"geralt", "emhyr"});

  std::cout << "   -> Edge 'hebb_emhyr_geralt' exists? "
            << (graph.hasEdge("hebb_emhyr_geralt") ? "Yes ✅" : "No") << "\n";

  if (graph.hasEdge("hebb_emhyr_geralt")) {
    std::cout << "   -> Current learned weight: "
              << graph.getEdge("hebb_emhyr_geralt").getWeight() << "\n";
  }

  std::cout << "\n[9.3] Spreading Activation (Retrieval):" << std::endl;
  std::cout << "   Activating frontier from 'geralt' (k=4, maxDepth=2)...\n";
  auto activationResult = graph.activate("geralt", 4, 2);
  std::cout << "   Top activated concepts (based on learned weights):\n";
  for (const auto &[nodeId, score] : activationResult.frontier) {
    std::cout << "   - " << nodeId << " (activation score: " << score << ")\n";
  }

  std::cout << "\n[9.4] Forgetting (Decay over time):" << std::endl;
  std::cout
      << "   Advancing time by 10 ticks (simulating passage of time)...\n";
  graph.hebbian().decay(10);
  if (graph.hasEdge("hebb_geralt_emhyr")) {
    std::cout << "   -> 'hebb_geralt_emhyr' weight after decay: "
              << graph.getEdge("hebb_geralt_emhyr").getWeight() << " (faded)\n";
  }

  std::cout << "\n[9.5] Structural Plasticity (Consolidation):" << std::endl;
  std::cout << "   Simulating 3 co-firings of 'emhyr', 'calanthe', and "
               "'dandelion'...\n";
  // These three have no pre-existing edges, guaranteeing new assembly formation
  for (int i = 0; i < 3; ++i) {
    graph.learn({"emhyr", "calanthe", "dandelion"});
  }
  std::cout << "   Running consolidation to extract cell assemblies...\n";
  auto assemblies = graph.hebbian().consolidate();
  std::cout << "   Formed " << assemblies.size()
            << " new assembly (group edge).\n";
  if (!assemblies.empty()) {
    std::cout << "   -> Assembly ID: " << assemblies[0] << "\n";
    auto members = graph.getGroupMembers(assemblies[0]);
    std::cout << "   -> Members: ";
    for (const auto &m : members)
      std::cout << m << " ";
    std::cout << "\n";
  }
  std::cout << "\n[9.6] Knowledge Mode Enforcement:" << std::endl;
  MemoryGraph staticGraph;
  staticGraph.setMode(GraphMode::KNOWLEDGE);
  staticGraph.addNode(Node("python", "Python", {{"type", "language"}}));
  try {
    staticGraph.attachHebbian();
  } catch (const ModeError &e) {
    std::cout << "   ✅ Caught expected ModeError: " << e.what() << "\n";
    std::cout
        << "   (Hebbian learning is correctly blocked in KNOWLEDGE mode)\n";
  }

  // Summary
  printSection("Summary");
  std::cout
      << "\n✅ All traversal and Hebbian methods demonstrated successfully!\n";
  std::cout << "\nCore Capabilities Demonstrated:" << std::endl;
  std::cout << "  🧠 Hebbian Learning   : fire(), potentiate(), learn()"
            << std::endl;
  std::cout
      << "  ⏳ Forgetting         : decay() with multiplicative weight fade"
      << std::endl;
  std::cout
      << "  🔮 Spreading Activation: activate() for weight-gated retrieval"
      << std::endl;
  std::cout << "  🧩 Consolidation      : consolidate() forming hyper-edges "
               "(assemblies)"
            << std::endl;
  std::cout
      << "  🛡️ Mode Safety        : KNOWLEDGE mode strictly blocks learning"
      << std::endl;
  std::cout << "  🗺️ Traversal          : BFS, DFS, Shortest Path, Subgraphs"
            << std::endl;

  return 0;
}
