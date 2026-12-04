#pragma once
// A minimal coroutine type for the query schedules. The coroutine starts suspended, runs when the
// scheduler resumes it, suspends at every co_await, and keeps its result or exception until the
// scheduler takes it. Single-threaded: only the scheduler's thread resumes it.
#include <coroutine>
#include <exception>
#include <utility>

namespace mars::search::coroutine {
template <class T>
class task {
public:
    struct promise_type {
        T value{};
        std::exception_ptr error;

        task get_return_object() {
            return task(std::coroutine_handle<promise_type>::from_promise(*this));
        }

        std::suspend_always initial_suspend() noexcept { return {}; }

        std::suspend_always final_suspend() noexcept { return {}; }

        void return_value(T v) { value = std::move(v); }

        void unhandled_exception() { error = std::current_exception(); }
    };

    task() = default;

    explicit task(std::coroutine_handle<promise_type> h) : handle_(h) {}

    task(task&& other) noexcept : handle_(std::exchange(other.handle_, {})) {}

    task& operator=(task&& other) noexcept {
        if (this != &other) {
            if (handle_)
                handle_.destroy();
            handle_ = std::exchange(other.handle_, {});
        }
        return *this;
    }

    task(const task&) = delete;
    task& operator=(const task&) = delete;

    ~task() {
        if (handle_)
            handle_.destroy();
    }

    // Runs to the next co_await (or the end); rethrows the coroutine's exception.
    void resume() {
        handle_.resume();
        if (handle_.promise().error)
            std::rethrow_exception(handle_.promise().error);
    }

    bool done() const { return handle_.done(); }

    T take() { return std::move(handle_.promise().value); }  // the result, once done()

private:
    std::coroutine_handle<promise_type> handle_;
};

// Suspends until the scheduler's next step.
using next_step = std::suspend_always;
}  // namespace mars::search::coroutine
