cmake_minimum_required(VERSION 3.8)
project(khepera4_thin_client)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)

add_executable(thin_client_node src/thin_client_node.cpp)
ament_target_dependencies(thin_client_node
  rclcpp
  geometry_msgs
  sensor_msgs
  std_msgs
)

install(TARGETS
  thin_client_node
  DESTINATION lib/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  find_package(ament_cmake_gtest REQUIRED)

  ament_add_gtest(test_watchdog test/test_watchdog.cpp)
  ament_target_dependencies(test_watchdog
    rclcpp
    geometry_msgs
    sensor_msgs
  )
endif()

ament_package()
