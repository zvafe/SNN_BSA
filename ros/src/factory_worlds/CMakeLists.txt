cmake_minimum_required(VERSION 3.8)
project(factory_worlds)

find_package(ament_cmake REQUIRED)

install(
  DIRECTORY worlds maps launch scripts
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
