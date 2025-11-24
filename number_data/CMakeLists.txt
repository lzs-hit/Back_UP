cmake_minimum_required(VERSION 3.16)
project(DigitDatasetGenerator)

# 查找 OpenCV
find_package(OpenCV REQUIRED)

# 设置 C++ 标准 - 使用 C++11 确保兼容性
set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 创建可执行文件
add_executable(digit_generator digit_generator.cpp)

# 链接 OpenCV 库
target_link_libraries(digit_generator ${OpenCV_LIBS})

# 输出信息
message(STATUS "OpenCV library status:")
message(STATUS "    version: ${OpenCV_VERSION}")
message(STATUS "    libraries: ${OpenCV_LIBS}")
message(STATUS "    include path: ${OpenCV_INCLUDE_DIRS}")
