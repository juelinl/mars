// mars._core: the Python bindings over the public C++ API (include/mars/). Only the plain
// functions and the index live here; python/mars/__init__.py builds the Python API on them.
// Arrays come in without copies and go out as NumPy arrays that own their memory; the GIL is
// released while the engine works.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <cstdint>
#include <mars/mars.hpp>
#include <string>
#include <utility>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace {
using queries_array = nb::ndarray<const float, nb::ndim<3>, nb::c_contig, nb::device::cpu>;
using truth_array = nb::ndarray<const int64_t, nb::ndim<2>, nb::c_contig, nb::device::cpu>;

// A rows x cols NumPy array that owns `values`.
template <typename T>
nb::ndarray<nb::numpy, T, nb::ndim<2>> numpy_matrix(std::vector<T>&& values,
                                                    size_t rows,
                                                    size_t cols) {
    auto* owner = new std::vector<T>(std::move(values));
    nb::capsule release(owner, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
    return nb::ndarray<nb::numpy, T, nb::ndim<2>>(owner->data(), {rows, cols}, release);
}

// References held for the life of the process, as raw pointers: a static nb::object would be
// released after the interpreter is gone. The exception classes mars/__init__.py defines
// (_set_exceptions) and the log handler (_set_log_handler, called with the GIL held).
PyObject *error_class = nullptr, *invalid_class = nullptr, *unsupported_class = nullptr,
         *file_class = nullptr, *log_handler = nullptr;

void hold(PyObject*& slot, nb::handle value) {
    PyObject* old = slot;
    slot = value.is_none() ? nullptr : value.inc_ref().ptr();
    Py_XDECREF(old);
}

void check_queries(const mars::index& index, const queries_array& queries) {
    const auto& info = index.info();
    const size_t tokens = queries.shape(1);
    if ((tokens != 16 && tokens != 32 && tokens != 64) || queries.shape(2) != info.dim)
        throw mars::invalid_argument_error("queries must have shape (n, t, " +
                                           std::to_string(info.dim) + ") with t = 16, 32 or 64");
}

nb::dict info_dict(const mars::index_info& info) {
    nb::dict d;
    d["path"] = info.path;
    d["id"] = info.id;
    d["dim"] = info.dim;
    d["num_documents"] = info.num_documents;
    d["num_tokens"] = info.num_tokens;
    d["num_leaves"] = info.num_leaves;
    d["placement"] = info.placement.str();
    d["threads"] = info.threads;
    d["lanes"] = info.lanes;
    d["kernels"] = info.kernels;
    d["load_ms"] = info.load_ms;
    return d;
}
}  // namespace

NB_MODULE(_core, m) {
    m.doc() = "MARS's C++ library; use the mars package.";

    m.def("_set_exceptions",
          [](nb::handle error, nb::handle invalid, nb::handle unsupported, nb::handle file) {
              hold(error_class, error);
              hold(invalid_class, invalid);
              hold(unsupported_class, unsupported);
              hold(file_class, file);
          });
    nb::register_exception_translator([](const std::exception_ptr& thrown, void*) {
        auto raise = [](PyObject* type, const char* what) {
            PyErr_SetString(type ? type : PyExc_RuntimeError, what);
        };
        try {
            std::rethrow_exception(thrown);
        } catch (const mars::invalid_argument_error& e) {
            raise(invalid_class, e.what());
        } catch (const mars::unsupported_error& e) {
            raise(unsupported_class, e.what());
        } catch (const mars::io_error& e) {
            raise(file_class, e.what());
        } catch (const mars::error& e) {
            raise(error_class, e.what());
        }
    });

    // Lines arrive from the engine's threads while the caller waits with the GIL released.
    // Set it before using the library: the sink is read without a lock.
    m.def(
        "_set_log_handler",
        [](nb::handle handler) {
            hold(log_handler, handler);
            if (!log_handler) {
                mars::set_log_sink({});
                return;
            }
            mars::set_log_sink([](mars::log_level level, std::string_view line) {
                nb::gil_scoped_acquire locked;
                if (!log_handler || !Py_IsInitialized())
                    return;
                try {
                    const nb::handle handler(log_handler);
                    handler(int(level), nb::str(line.data(), line.size()));
                } catch (nb::python_error& e) {
                    e.discard_as_unraisable("mars log handler");
                }
            });
        },
        nb::arg("handler").none());

    m.def("version", &mars::version);

    nb::class_<mars::passage_reader>(m, "_PassageReader")
        .def(nb::init<const std::string&, const std::string&, size_t>())
        .def("read", &mars::passage_reader::read, nb::call_guard<nb::gil_scoped_release>());

    m.def(
        "build",
        [](const std::string& embeddings,
           const std::string& document_lengths,
           const std::string& out,
           size_t threads,
           std::vector<std::string> shard_roots,
           const std::string& config_json,
           const std::string& config_dir,
           const std::string& provenance) {
            mars::build_options options;
            options.threads = threads;
            options.shard_roots = std::move(shard_roots);
            options.config_json = config_json;
            options.config_dir = config_dir;
            options.provenance = provenance;
            mars::build(embeddings, document_lengths, out, options);
        },
        "embeddings"_a,
        "document_lengths"_a,
        "out"_a,
        "threads"_a,
        "shard_roots"_a,
        "config_json"_a,
        "config_dir"_a,
        "provenance"_a,
        nb::call_guard<nb::gil_scoped_release>());

    m.def(
        "build_configuration",
        [](const std::string& embeddings,
           const std::string& document_lengths,
           size_t threads,
           const std::string& config_json,
           const std::string& config_dir) {
            mars::build_options options;
            options.threads = threads;
            options.config_json = config_json;
            options.config_dir = config_dir;
            return mars::build_configuration(embeddings, document_lengths, options);
        },
        nb::call_guard<nb::gil_scoped_release>());

    m.def("describe_index", [](const std::string& path) {
        const auto contents = mars::describe_index(path);
        nb::dict d;
        d["id"] = contents.id;
        d["dim"] = contents.dim;
        d["num_documents"] = contents.num_documents;
        d["num_tokens"] = contents.num_tokens;
        d["num_leaves"] = contents.num_leaves;
        nb::list files;
        for (const auto& file : contents.files) {
            nb::dict f;
            f["path"] = file.path;
            f["kind"] = file.kind;
            f["layout"] = file.layout;
            f["bits"] = file.bits;
            f["bytes"] = file.bytes;
            f["crc32c"] = file.crc32c;
            files.append(f);
        }
        d["files"] = files;
        nb::dict tiers;
        for (const auto& [tier, layout] : contents.tiers)
            tiers[tier.c_str()] = layout;
        d["tiers"] = tiers;
        return d;
    });

    m.def("verify_index",
          &mars::verify_index,
          "path"_a,
          "require_hashes"_a,
          nb::call_guard<nb::gil_scoped_release>());

    m.def("estimate_memory", [](const std::string& path) {
        const auto estimate = mars::estimate_memory(path);
        nb::dict d;
        d["ivf"] = estimate.ivf;
        d["flat"] = estimate.flat;
        d["residual"] = estimate.residual;
        d["always"] = estimate.always;
        return d;
    });

    nb::class_<mars::index>(m, "_Index")
        .def_static(
            "open",
            [](const std::string& path,
               const std::string& placement,
               size_t threads,
               size_t lanes,
               const std::string& device) {
                mars::open_options options;
                options.placement = mars::placement::parse(placement);
                options.threads = threads;
                options.lanes = lanes;
                options.device = device;
                return mars::index::open(path, options);
            },
            nb::call_guard<nb::gil_scoped_release>())
        .def("info", [](const mars::index& index) { return info_dict(index.info()); })
        .def("search",
             [](const mars::index& index,
                queries_array queries,
                size_t k,
                double target_recall,
                size_t n_probe,
                size_t k_doc,
                double c_shortlist) {
                 check_queries(index, queries);
                 mars::search_settings settings;
                 settings.k = k;
                 settings.query_tokens = queries.shape(1);
                 settings.target_recall = target_recall;
                 settings.n_probe = n_probe;
                 settings.k_doc = k_doc;
                 settings.c_shortlist = c_shortlist;
                 const size_t num_queries = queries.shape(0);
                 mars::search_results results;
                 {
                     nb::gil_scoped_release unlocked;
                     results = index.search(queries.data(), num_queries, settings);
                 }
                 return nb::make_tuple(
                     numpy_matrix(std::move(results.scores), num_queries, results.k),
                     numpy_matrix(std::move(results.ids), num_queries, results.k),
                     results.wall_ms);
             })
        .def("tune",
             [](mars::index& index,
                queries_array queries,
                truth_array ground_truth,
                size_t k,
                std::vector<double> targets,
                double margin,
                size_t repeats,
                double gamma,
                bool refit_gamma,
                bool write) {
                 check_queries(index, queries);
                 if (ground_truth.shape(0) != queries.shape(0))
                     throw mars::invalid_argument_error("ground_truth needs one row per query");
                 mars::tune_options options;
                 options.k = k;
                 options.query_tokens = queries.shape(1);
                 options.targets = std::move(targets);
                 options.margin = margin;
                 options.repeats = repeats;
                 options.gamma = gamma;
                 options.refit_gamma = refit_gamma;
                 options.write = write;
                 mars::tuning_result result;
                 {
                     nb::gil_scoped_release unlocked;
                     result = index.tune(queries.data(),
                                         queries.shape(0),
                                         ground_truth.data(),
                                         ground_truth.shape(1),
                                         options);
                 }
                 nb::list settings;
                 for (const auto& s : result.settings) {
                     nb::dict d;
                     d["target"] = s.target;
                     d["required"] = s.required;
                     d["reachable"] = s.reachable;
                     d["n_probe"] = s.n_probe;
                     d["k_doc"] = s.k_doc;
                     d["c_shortlist"] = s.c_shortlist;
                     d["recall"] = s.recall;
                     d["qps"] = s.qps;
                     settings.append(d);
                 }
                 nb::dict d;
                 d["gamma"] = result.gamma;
                 d["gamma_fitted"] = result.gamma_fitted;
                 d["settings"] = settings;
                 return d;
             });
}
