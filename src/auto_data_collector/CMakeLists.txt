cmake_minimum_required(VERSION 3.8)
project(auto_data_collector)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(image_transport REQUIRED)
find_package(OpenCV REQUIRED)
find_package(jsoncpp REQUIRED)

find_package(PkgConfig REQUIRED)
pkg_check_modules(JSONCPP REQUIRED jsoncpp)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  # the following line skips the linter which checks for copyrights
  # comment the line when a copyright and license is added to all source files
  set(ament_cmake_copyright_FOUND TRUE)
  # the following line skips cpplint (only works in a git repo)
  # comment the line when this package is in a git repo and when
  # a copyright and license is added to all source files
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

add_executable(auto_data_collector ~/Vision_Arena_2025/src/auto_data_collector/src/auto_data_collector.cpp)

ament_target_dependencies(auto_data_collector 
  rclcpp 
  cv_bridge 
  sensor_msgs 
  std_msgs 
  geometry_msgs
  jsoncpp
)

target_link_libraries(auto_data_collector 
  ${OpenCV_LIBS}
  ${JSONCPP_LIBRARIES}
  ${jsoncpp_LIBRARIES}
)

target_include_directories(auto_data_collector PRIVATE
  ${JSONCPP_INCLUDE_DIRS}
)

install(TARGETS
  auto_data_collector
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY
  launch
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
