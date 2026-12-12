# Focused unit tests for Observer hooks and RakeCollisionChecker.
# Built with -Wall -Wextra via CompilerSettings.cmake.

add_executable(test_observer
    test_observer.cc
)
target_link_libraries(test_observer PRIVATE vamp::vamp)
target_compile_options(test_observer PRIVATE -Wall -Wextra)

add_executable(test_rake_collision_checker
    test_rake_collision_checker.cc
)
target_link_libraries(test_rake_collision_checker PRIVATE vamp::vamp)
target_compile_options(test_rake_collision_checker PRIVATE -Wall -Wextra)

add_test(NAME observer COMMAND test_observer)
add_test(NAME rake_collision_checker COMMAND test_rake_collision_checker)
