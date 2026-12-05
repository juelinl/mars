#pragma once
// The public functions' error boundary: runs a body and rethrows what escapes it as the public
// exception types (include/mars/errors.hpp).
#include <new>
#include <stdexcept>
#include <system_error>
#include <utility>
#include "mars/errors.hpp"

namespace mars::api {
template <typename Body>
decltype(auto) guarded(Body&& body) {
    try {
        return std::forward<Body>(body)();
    } catch (const mars::error&) {
        throw;
    } catch (const std::bad_alloc&) {
        throw;
    } catch (const std::invalid_argument& e) {
        throw invalid_argument_error(e.what());
    } catch (const std::out_of_range& e) {
        throw invalid_argument_error(e.what());
    } catch (const std::system_error& e) {  // file system and stream failures
        throw io_error(e.what());
    } catch (const std::exception& e) {
        throw error(e.what());
    }
}

// Throws unsupported_error unless this CPU has the AVX-512 features MARS is built for.
void require_cpu();
}  // namespace mars::api
