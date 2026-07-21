#include <Python.h>
#include <algorithm>
#include <cmath>
#include <queue>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using Interval = std::pair<int, int>;
using ReservationPerPos = std::unordered_map<int, std::unordered_map<int, int>>;

struct Node {
    int f;
    int g;
    int x;
    int y;
    int pos_idx;
    int interval_idx;
    int time;
    int parent;
    int self_index;
};

struct NodeCompare {
    // Comparator mirrors Python's tuple ordering used in the heap: (f, g, pos(x, y), interval_idx, time, parent...).
    // The `nodes` pointer is used to recursively compare ancestors when earlier fields tie,
    // matching namedtuple behaviour where the parent field itself is a Node.
    const std::vector<Node> *nodes;

    explicit NodeCompare(const std::vector<Node> *nodes_ptr = nullptr) : nodes(nodes_ptr) {}

    int compare_nodes(const Node &a, const Node &b) const {
        auto key_a = std::tie(a.f, a.g, a.x, a.y, a.interval_idx, a.time);
        auto key_b = std::tie(b.f, b.g, b.x, b.y, b.interval_idx, b.time);
        if (key_a < key_b) {
            return -1;
        }
        if (key_a > key_b) {
            return 1;
        }

        // Tie-break using parents recursively (None < any node).
        if (a.parent == b.parent) {
            return 0;
        }
        if (a.parent < 0) {
            return -1;
        }
        if (b.parent < 0) {
            return 1;
        }
        if (nodes == nullptr ||
            a.parent >= static_cast<int>(nodes->size()) ||
            b.parent >= static_cast<int>(nodes->size())) {
            return (a.parent > b.parent) - (a.parent < b.parent);
        }
        return compare_nodes((*nodes)[a.parent], (*nodes)[b.parent]);
    }

    bool operator()(const Node &a, const Node &b) const {
        // priority_queue expects `true` when `a` has lower priority than `b`
        return compare_nodes(a, b) > 0;
    }
};

struct Key {
    int pos_idx;
    int interval_idx;
    int time;

    bool operator==(const Key &other) const {
        return pos_idx == other.pos_idx && interval_idx == other.interval_idx && time == other.time;
    }
};

struct KeyHash {
    std::size_t operator()(const Key &k) const {
        std::size_t h1 = std::hash<int>{}(k.pos_idx);
        std::size_t h2 = std::hash<int>{}(k.interval_idx);
        std::size_t h3 = std::hash<int>{}(k.time);
        return h1 ^ (h2 << 1) ^ (h3 << 2);
    }
};

inline int manhattan(int x1, int y1, int x2, int y2) {
    return std::abs(x1 - x2) + std::abs(y1 - y2);
}

inline int owner_at_time(const ReservationPerPos &res_map, int pos_idx, int t) {
    auto it = res_map.find(pos_idx);
    if (it == res_map.end()) {
        return -1;
    }
    auto it2 = it->second.find(t);
    if (it2 == it->second.end()) {
        return -1;
    }
    return it2->second;
}

std::vector<Interval> build_safe_intervals(const ReservationPerPos &res_map,
                                           int pos_idx,
                                           int agent_id,
                                           int max_time) {
    std::vector<int> blocked;
    auto it = res_map.find(pos_idx);
    if (it != res_map.end()) {
        blocked.reserve(it->second.size());
        for (const auto &entry : it->second) {
            if (entry.second != agent_id && entry.first <= max_time) {
                blocked.push_back(entry.first);
            }
        }
    }

    std::sort(blocked.begin(), blocked.end());
    blocked.erase(std::unique(blocked.begin(), blocked.end()), blocked.end());

    std::vector<Interval> intervals;
    int current_start = 0;
    for (int t : blocked) {
        if (t < current_start) {
            continue;
        }
        if (current_start <= t - 1) {
            intervals.emplace_back(current_start, t - 1);
        }
        current_start = t + 1;
    }
    if (current_start <= max_time) {
        intervals.emplace_back(current_start, max_time);
    }
    return intervals;
}

bool edge_is_safe(const ReservationPerPos &res_map,
                  int agent_id,
                  int src_idx,
                  int dst_idx,
                  int depart_time,
                  int arrival_time) {
    if (arrival_time <= depart_time) {
        return false;
    }
    
    // Fetch all occupants first, matching Python implementation order
    int occupant_at_depart_dest = owner_at_time(res_map, dst_idx, depart_time);
    int occupant_at_arrival_src = owner_at_time(res_map, src_idx, arrival_time);
    int occupant_at_arrival_dest = owner_at_time(res_map, dst_idx, arrival_time);
    
    // Check destination occupancy at arrival time
    if (occupant_at_arrival_dest != -1 && occupant_at_arrival_dest != agent_id) {
        return false;
    }
    
    // Prevent swap conflicts (agent A moves src->dst while B moves dst->src)
    if (occupant_at_depart_dest != -1 && occupant_at_arrival_src != -1 &&
        occupant_at_depart_dest == occupant_at_arrival_src &&
        occupant_at_depart_dest != agent_id) {
        return false;
    }
    return true;
}

bool parse_blocked(PyObject *blocked_obj,
                   int width,
                   int height,
                   std::vector<char> &blocked) {
    PyObject *iter = PyObject_GetIter(blocked_obj);
    if (!iter) {
        PyErr_SetString(PyExc_TypeError, "blocked cells must be iterable");
        return false;
    }

    PyObject *item;
    while ((item = PyIter_Next(iter))) {
        if (!PyTuple_Check(item) || PyTuple_Size(item) != 2) {
            Py_DECREF(item);
            Py_DECREF(iter);
            PyErr_SetString(PyExc_ValueError, "blocked positions must be 2-tuples");
            return false;
        }
        long x = PyLong_AsLong(PyTuple_GET_ITEM(item, 0));
        long y = PyLong_AsLong(PyTuple_GET_ITEM(item, 1));
        Py_DECREF(item);
        if (x < 0 || y < 0 || x >= width || y >= height) {
            Py_DECREF(iter);
            PyErr_SetString(PyExc_ValueError, "blocked position out of bounds");
            return false;
        }
        int idx = static_cast<int>(y) * width + static_cast<int>(x);
        blocked[idx] = 1;
    }
    Py_DECREF(iter);
    return PyErr_Occurred() == nullptr;
}

bool parse_reservations(PyObject *reservations_obj,
                        int width,
                        int height,
                        ReservationPerPos &res_map) {
    if (!PyDict_Check(reservations_obj)) {
        PyErr_SetString(PyExc_TypeError, "reservations must be a dict");
        return false;
    }

    PyObject *key, *value;
    Py_ssize_t pos = 0;
    while (PyDict_Next(reservations_obj, &pos, &key, &value)) {
        if (!PyTuple_Check(key) || PyTuple_Size(key) != 2) {
            PyErr_SetString(PyExc_ValueError, "reservation keys must be position tuples");
            return false;
        }
        long x = PyLong_AsLong(PyTuple_GET_ITEM(key, 0));
        long y = PyLong_AsLong(PyTuple_GET_ITEM(key, 1));
        if (x < 0 || y < 0 || x >= width || y >= height) {
            PyErr_SetString(PyExc_ValueError, "reservation position out of bounds");
            return false;
        }
        if (!PyDict_Check(value)) {
            PyErr_SetString(PyExc_ValueError, "reservation values must be dicts");
            return false;
        }
        int idx = static_cast<int>(y) * width + static_cast<int>(x);
        std::unordered_map<int, int> times;

        PyObject *t_key, *t_val;
        Py_ssize_t inner_pos = 0;
        while (PyDict_Next(value, &inner_pos, &t_key, &t_val)) {
            long t = PyLong_AsLong(t_key);
            long owner = PyLong_AsLong(t_val);
            if (t < 0) {
                continue;
            }
            times[static_cast<int>(t)] = static_cast<int>(owner);
        }
        res_map.emplace(idx, std::move(times));
    }
    return true;
}

std::vector<int> neighbors(int pos_idx,
                           int width,
                           int height,
                           const std::vector<char> &blocked) {
    int x = pos_idx % width;
    int y = pos_idx / width;
    std::vector<int> result;
    result.reserve(4);
    const int dx[4] = {1, -1, 0, 0};
    const int dy[4] = {0, 0, 1, -1};
    for (int i = 0; i < 4; ++i) {
        int nx = x + dx[i];
        int ny = y + dy[i];
        if (nx < 0 || ny < 0 || nx >= width || ny >= height) {
            continue;
        }
        int nidx = ny * width + nx;
        if (!blocked[nidx]) {
            result.push_back(nidx);
        }
    }
    return result;
}

std::vector<std::pair<int, std::pair<int, int>>> reconstruct_path(
    const std::vector<Node> &nodes,
    int goal_index,
    int width) {
    std::vector<std::pair<int, std::pair<int, int>>> sequence;
    int cursor = goal_index;
    while (cursor >= 0) {
        const Node &n = nodes[cursor];
        int x = n.pos_idx % width;
        int y = n.pos_idx / width;
        sequence.emplace_back(n.time, std::make_pair(x, y));
        cursor = n.parent;
    }
    std::reverse(sequence.begin(), sequence.end());

    std::vector<std::pair<int, std::pair<int, int>>> expanded;
    for (std::size_t i = 0; i + 1 < sequence.size(); ++i) {
        auto [t, pos] = sequence[i];
        auto [next_t, next_pos] = sequence[i + 1];
        expanded.emplace_back(t, pos);
        if (next_t - t > 1) {
            for (int step = t + 1; step < next_t; ++step) {
                expanded.emplace_back(step, pos);
            }
        }
        expanded.emplace_back(next_t, next_pos);
    }
    if (sequence.size() == 1) {
        expanded = sequence;
    } else if (!sequence.empty() && expanded.back() != sequence.back()) {
        expanded.push_back(sequence.back());
    }
    return expanded;
}

// This planner is stateless: it never mutates reservations or task ownership.
// Task assignment/non-reassignment is enforced in the Python layer.
PyObject *plan_internal(int width,
                         int height,
                         PyObject *blocked_obj,
                         PyObject *reservations_obj,
                         int max_time,
                        int agent_id,
                        int start_x,
                        int start_y,
                        int start_time,
                        int goal_x,
                        int goal_y) {
    if (width <= 0 || height <= 0) {
        PyErr_SetString(PyExc_ValueError, "width and height must be positive");
        return nullptr;
    }
    if (start_x < 0 || start_y < 0 || start_x >= width || start_y >= height ||
        goal_x < 0 || goal_y < 0 || goal_x >= width || goal_y >= height) {
        PyErr_SetString(PyExc_ValueError, "start/goal out of bounds");
        return nullptr;
    }

    const int start_idx = start_y * width + start_x;
    const int goal_idx = goal_y * width + goal_x;

    std::vector<char> blocked(static_cast<std::size_t>(width * height), 0);
    if (!parse_blocked(blocked_obj, width, height, blocked)) {
        return nullptr;
    }
    if (blocked[start_idx] || blocked[goal_idx]) {
        Py_RETURN_NONE;
    }

    ReservationPerPos res_map;
    if (!parse_reservations(reservations_obj, width, height, res_map)) {
        return nullptr;
    }

    using CacheKey = long long;
    std::unordered_map<CacheKey, std::vector<Interval>> interval_cache;
    auto cache_key = [](int pos_idx, int agent_id) -> CacheKey {
        return (static_cast<long long>(pos_idx) << 32) | static_cast<unsigned int>(agent_id);
    };

    auto safe_intervals = [&](int pos_idx) {
        CacheKey key = cache_key(pos_idx, agent_id);
        auto it = interval_cache.find(key);
        if (it != interval_cache.end()) {
            return it->second;
        }
        auto intervals = build_safe_intervals(res_map, pos_idx, agent_id, max_time);
        interval_cache.emplace(key, intervals);
        return interval_cache[key];
    };

    if (start_idx == goal_idx) {
        PyObject *result = PyList_New(1);
        PyObject *tup_pos = PyTuple_New(2);
        PyTuple_SET_ITEM(tup_pos, 0, PyLong_FromLong(start_x));
        PyTuple_SET_ITEM(tup_pos, 1, PyLong_FromLong(start_y));
        PyObject *entry = PyTuple_New(2);
        PyTuple_SET_ITEM(entry, 0, PyLong_FromLong(start_time));
        Py_INCREF(tup_pos);
        PyTuple_SET_ITEM(entry, 1, tup_pos);
        PyList_SET_ITEM(result, 0, entry);
        Py_DECREF(tup_pos);
        return result;
    }

    auto start_intervals = safe_intervals(start_idx);
    if (start_intervals.empty()) {
        Py_RETURN_NONE;
    }

    int start_interval_idx = -1;
    int adjusted_start_time = start_time;
    for (std::size_t i = 0; i < start_intervals.size(); ++i) {
        int s = start_intervals[i].first;
        int e = start_intervals[i].second;
        if (s <= start_time && start_time <= e) {
            start_interval_idx = static_cast<int>(i);
            break;
        }
        if (start_time < s) {
            start_interval_idx = static_cast<int>(i);
            adjusted_start_time = s;
            break;
        }
    }
    if (start_interval_idx < 0) {
        Py_RETURN_NONE;
    }

    std::vector<Node> all_nodes;
    NodeCompare cmp(&all_nodes);
    std::priority_queue<Node, std::vector<Node>, NodeCompare> open_set(cmp);
    Node start_node;
    start_node.g = 0;
    start_node.x = start_x;
    start_node.y = start_y;
    start_node.interval_idx = start_interval_idx;
    start_node.pos_idx = start_idx;
    start_node.time = adjusted_start_time;
    start_node.parent = -1;
    start_node.f = manhattan(start_x, start_y, goal_x, goal_y);
    start_node.self_index = 0;

    all_nodes.push_back(start_node);
    open_set.push(start_node);

    std::unordered_map<Key, int, KeyHash> visited;

    while (!open_set.empty()) {
        Node current = open_set.top();
        open_set.pop();

        Key k{current.pos_idx, current.interval_idx, current.time};
        auto visited_it = visited.find(k);
        if (visited_it != visited.end() && visited_it->second <= current.g) {
            continue;
        }
        visited[k] = current.g;

        if (current.pos_idx == goal_idx) {
            auto expanded = reconstruct_path(all_nodes, current.self_index, width);
            PyObject *result = PyList_New(static_cast<Py_ssize_t>(expanded.size()));
            for (std::size_t i = 0; i < expanded.size(); ++i) {
                PyObject *pos_tuple = PyTuple_New(2);
                PyTuple_SET_ITEM(pos_tuple, 0, PyLong_FromLong(expanded[i].second.first));
                PyTuple_SET_ITEM(pos_tuple, 1, PyLong_FromLong(expanded[i].second.second));
                PyObject *entry = PyTuple_New(2);
                PyTuple_SET_ITEM(entry, 0, PyLong_FromLong(expanded[i].first));
                Py_INCREF(pos_tuple);
                PyTuple_SET_ITEM(entry, 1, pos_tuple);
                PyList_SET_ITEM(result, static_cast<Py_ssize_t>(i), entry);
                Py_DECREF(pos_tuple);
            }
            return result;
        }

        const auto &intervals_current = safe_intervals(current.pos_idx);
        if (current.interval_idx < 0 || current.interval_idx >= static_cast<int>(intervals_current.size())) {
            continue;
        }
        const Interval &cur_interval = intervals_current[current.interval_idx];

        auto neigh = neighbors(current.pos_idx, width, height, blocked);
        for (int nidx : neigh) {
            auto dest_intervals = safe_intervals(nidx);
            if (dest_intervals.empty()) {
                continue;
            }
            int nx = nidx % width;
            int ny = nidx / width;
            for (std::size_t i = 0; i < dest_intervals.size(); ++i) {
                int interval_start = dest_intervals[i].first;
                int interval_end = dest_intervals[i].second;
                int earliest_arrival = std::max(current.time + 1, interval_start);
                if (earliest_arrival > interval_end) {
                    continue;
                }
                int wait_time = earliest_arrival - (current.time + 1);
                int depart_time = current.time + wait_time;
                if (depart_time > cur_interval.second) {
                    continue;
                }
                if (!edge_is_safe(res_map, agent_id, current.pos_idx, nidx, current.time, earliest_arrival)) {
                    continue;
                }
                int g_cost = earliest_arrival - adjusted_start_time;
                int h_cost = manhattan(nx, ny, goal_x, goal_y);

                Node next;
                next.g = g_cost;
                next.x = nx;
                next.y = ny;
                next.time = earliest_arrival;
                next.pos_idx = nidx;
                next.interval_idx = static_cast<int>(i);
                next.parent = current.self_index;
                next.self_index = static_cast<int>(all_nodes.size());
                next.f = g_cost + h_cost;
                all_nodes.push_back(next);
                open_set.push(next);
            }
        }
    }

    Py_RETURN_NONE;
}

PyObject *plan_sipp(PyObject *, PyObject *args) {
    int width, height, max_time, agent_id;
    int start_x, start_y, start_time, goal_x, goal_y;
    PyObject *blocked_obj = nullptr;
    PyObject *reservations_obj = nullptr;
    if (!PyArg_ParseTuple(args,
                          "iiOOiiiiiii:plan_sipp",
                          &width,
                          &height,
                          &blocked_obj,
                          &reservations_obj,
                          &max_time,
                          &agent_id,
                          &start_x,
                          &start_y,
                          &start_time,
                          &goal_x,
                          &goal_y)) {
        return nullptr;
    }

    return plan_internal(width,
                         height,
                         blocked_obj,
                         reservations_obj,
                         max_time,
                         agent_id,
                         start_x,
                         start_y,
                         start_time,
                         goal_x,
                         goal_y);
}

PyMethodDef SharpCppMethods[] = {
    {"plan_sipp", (PyCFunction)plan_sipp, METH_VARARGS, "Compute SIPP plan using C++ (fast path)."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef SharpCppModule = {
    PyModuleDef_HEAD_INIT,
    "sharp_cpp_ext",
    "C++ accelerated primitives for SHARP.",
    -1,
    SharpCppMethods,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
};

}  // namespace

PyMODINIT_FUNC PyInit_sharp_cpp_ext(void) {
    return PyModule_Create(&SharpCppModule);
}