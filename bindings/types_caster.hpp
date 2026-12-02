// bindings/types_caster.hpp
#pragma once
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <nlohmann/json.hpp>

namespace py = pybind11;

namespace pybind11 {
namespace detail {

template <>
struct type_caster<nlohmann::json> {
public:
    PYBIND11_TYPE_CASTER(nlohmann::json, _("json"));

    // Python -> C++ conversion
    bool load(handle src, bool convert) {
        try {
            py::object obj = py::reinterpret_borrow<py::object>(src);
            
            if (obj.is_none()) {
                value = nlohmann::json(); // JSON null
                return true;
            }
            // Check bool BEFORE int, because in Python bool is a subclass of int
            if (py::isinstance<py::bool_>(obj)) {
                value = obj.cast<bool>();
                return true;
            }
            if (py::isinstance<py::int_>(obj)) {
                value = obj.cast<long long>();
                return true;
            }
            if (py::isinstance<py::float_>(obj)) {
                value = obj.cast<double>();
                return true;
            }
            if (py::isinstance<py::str>(obj)) {
                value = obj.cast<std::string>();
                return true;
            }
            if (py::isinstance<py::list>(obj)) {
                value = nlohmann::json::array();
                for (auto item : obj.cast<py::list>()) {
                    type_caster<nlohmann::json> sub_caster;
                    if (!sub_caster.load(py::handle(item), convert)) {
                        return false;
                    }
                    value.push_back(std::move(sub_caster.value));
                }
                return true;
            }
            if (py::isinstance<py::dict>(obj)) {
                value = nlohmann::json::object();
                for (auto item : obj.cast<py::dict>()) {
                    std::string key = py::str(item.first);
                    type_caster<nlohmann::json> sub_caster;
                    if (!sub_caster.load(item.second, convert)) {
                        return false;
                    }
                    value[key] = std::move(sub_caster.value);
                }
                return true;
            }
            return false;
        } catch (...) {
            return false;
        }
    }

    // C++ -> Python conversion
    static handle cast(const nlohmann::json &src, return_value_policy /* policy */, handle /* parent */) {
        if (src.is_null()) return py::none().release();
        if (src.is_boolean()) return py::bool_(src.get<bool>()).release();
        if (src.is_number_integer()) return py::int_(src.get<long long>()).release();
        if (src.is_number_unsigned()) return py::int_(src.get<unsigned long long>()).release();
        if (src.is_number_float()) return py::float_(src.get<double>()).release();
        if (src.is_string()) return py::str(src.get<std::string>()).release();
        if (src.is_array()) {
            py::list list;
            for (const auto &item : src) {
                list.append(cast(item, return_value_policy::automatic, {}));
            }
            return list.release();
        }
        if (src.is_object()) {
            py::dict dict;
            for (auto it = src.begin(); it != src.end(); ++it) {
                dict[py::str(it.key())] = cast(it.value(), return_value_policy::automatic, {});
            }
            return dict.release();
        }
        return py::str(src.dump()).release();
    }
};

} // namespace detail
} // namespace pybind11
