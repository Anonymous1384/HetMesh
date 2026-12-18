#pragma once

#include <stdexcept>
#include <string>

namespace test {

inline void check(bool condition, const char* expression, const char* file, int line) {
    if (!condition) {
        throw std::runtime_error(std::string(file) + ":" + std::to_string(line) +
                                 " failed check: " + expression);
    }
}

template <class Exception, class Function>
void expect_error(Function run, const char* expression, const char* file, int line) {
    try {
        run();
    } catch (const Exception&) {
        return;
    }
    check(false, expression, file, line);
}

}  // namespace test

#define CHECK(...) test::check((__VA_ARGS__), #__VA_ARGS__, __FILE__, __LINE__)
#define EXPECT_ERROR(type, ...) \
    test::expect_error<type>([&] { (void)(__VA_ARGS__); }, #__VA_ARGS__, __FILE__, __LINE__)
