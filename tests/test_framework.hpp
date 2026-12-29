#pragma once

#include <cmath>
#include <cstdlib>
#include <exception>
#include <functional>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace kvmesh::test {

struct TestCase {
  std::string name;
  std::function<void()> fn;
};

inline std::vector<TestCase>& registry() {
  static std::vector<TestCase> tests;
  return tests;
}

struct TestRegistrar {
  TestRegistrar(std::string name, std::function<void()> fn) {
    registry().push_back({std::move(name), std::move(fn)});
  }
};

class AssertionFailure : public std::exception {
 public:
  explicit AssertionFailure(std::string msg) : msg_(std::move(msg)) {}
  const char* what() const noexcept override { return msg_.c_str(); }

 private:
  std::string msg_;
};

#define KVMESH_TEST(name)                                                 \
  static void test_fn_##name();                                           \
  static ::kvmesh::test::TestRegistrar registrar_##name(#name, test_fn_##name); \
  static void test_fn_##name()

#define KVMESH_CHECK(expr)                                                \
  do {                                                                    \
    if (!(expr)) {                                                        \
      std::ostringstream oss;                                             \
      oss << __FILE__ << ":" << __LINE__ << ": CHECK failed: " #expr;     \
      throw ::kvmesh::test::AssertionFailure(oss.str());                  \
    }                                                                     \
  } while (false)

#define KVMESH_CHECK_EQ(lhs, rhs)                                         \
  do {                                                                    \
    const auto& _l = (lhs);                                               \
    const auto& _r = (rhs);                                               \
    if (!(_l == _r)) {                                                    \
      std::ostringstream oss;                                             \
      oss << __FILE__ << ":" << __LINE__ << ": CHECK_EQ failed: " #lhs    \
          << " (" << _l << ") != " #rhs << " (" << _r << ")";             \
      throw ::kvmesh::test::AssertionFailure(oss.str());                  \
    }                                                                     \
  } while (false)

#define KVMESH_CHECK_NEAR(lhs, rhs, tol)                                  \
  do {                                                                    \
    const double _l = static_cast<double>(lhs);                           \
    const double _r = static_cast<double>(rhs);                           \
    if (std::fabs(_l - _r) > static_cast<double>(tol)) {                  \
      std::ostringstream oss;                                             \
      oss << __FILE__ << ":" << __LINE__ << ": CHECK_NEAR failed: " #lhs  \
          << " (" << _l << ") vs " #rhs << " (" << _r << ") tol=" << (tol); \
      throw ::kvmesh::test::AssertionFailure(oss.str());                  \
    }                                                                     \
  } while (false)

inline int run_all_tests() {
  int passed = 0;
  int failed = 0;
  for (const auto& tc : registry()) {
    try {
      tc.fn();
      std::cout << "[  PASS  ] " << tc.name << "\n";
      ++passed;
    } catch (const std::exception& ex) {
      std::cerr << "[  FAIL  ] " << tc.name << ": " << ex.what() << "\n";
      ++failed;
    } catch (...) {
      std::cerr << "[  FAIL  ] " << tc.name << ": unknown exception\n";
      ++failed;
    }
  }
  std::cout << "\nSummary: " << passed << " passed, " << failed << " failed\n";
  return failed == 0 ? 0 : 1;
}

}  // namespace kvmesh::test
