include(Catch)

add_executable(vamp_tests
    test_collision_math.cc
    test_vector.cc
    test_halton.cc
    test_capt.cc
    test_polytope.cc
)

target_link_libraries(vamp_tests PRIVATE vamp_cpp Catch2::Catch2WithMain)

catch_discover_tests(vamp_tests)

# Fork-ported assert-based unit tests for Observer hooks and RakeCollisionChecker.
# Kept as standalone executables (matching saahu27/vamp PR #3) so they do not
# depend on Catch2 macros and stay easy to bisect against the fork oracle.
add_executable(test_observer
    test_observer.cc
)
target_link_libraries(test_observer PRIVATE vamp::vamp)
target_compile_options(test_observer PRIVATE -Wall -Wextra)
add_test(NAME observer COMMAND test_observer)

add_executable(test_rake_collision_checker
    test_rake_collision_checker.cc
)
target_link_libraries(test_rake_collision_checker PRIVATE vamp::vamp)
target_compile_options(test_rake_collision_checker PRIVATE -Wall -Wextra)
add_test(NAME rake_collision_checker COMMAND test_rake_collision_checker)
