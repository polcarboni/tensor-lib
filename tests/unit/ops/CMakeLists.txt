add_executable(ops_unit_tests
    test_fillstorage.cpp
    test_binary.cpp)

target_link_libraries(ops_unit_tests
    PRIVATE
    Catch2::Catch2WithMain
    tensor_lib)

catch_discover_tests(ops_unit_tests PROPERTIES
    LABELS "ops")