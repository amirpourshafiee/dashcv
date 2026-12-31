# Your project: find_package on an installed DASH library. The automated builds use it to check the package.
cmake_minimum_required(VERSION 3.20)
project(example LANGUAGES CXX)
find_package(dashsdk 1.0 REQUIRED)
add_executable(example example.cpp)
target_compile_features(example PRIVATE cxx_std_17)
target_link_libraries(example PRIVATE dashsdk::dashsdk)
