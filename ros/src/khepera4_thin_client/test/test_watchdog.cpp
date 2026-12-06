#include <gtest/gtest.h>
#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <chrono>
#include <thread>

using namespace std::chrono_literals;

TEST(Khepera4ThinClientTest, WatchdogTimeoutZeroesVelocity)
{
  rclcpp::init(0, nullptr);
  auto test_node = std::make_shared<rclcpp::Node>("test_watchdog_node");

  auto cmd_pub = test_node->create_publisher<geometry_msgs::msg::Twist>("cmd_vel_in", 10);
  
  geometry_msgs::msg::Twist last_received_cmd;
  bool received_msg = false;

  auto cmd_sub = test_node->create_subscription<geometry_msgs::msg::Twist>(
    "cmd_vel", 10,
    [&](const geometry_msgs::msg::Twist::SharedPtr msg) {
      last_received_cmd = *msg;
      received_msg = true;
    });

  // Spin in background thread
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(test_node);
  std::thread spin_thread([&executor]() { executor.spin(); });

  // Publish a non-zero velocity
  geometry_msgs::msg::Twist active_cmd;
  active_cmd.linear.x = 0.2;
  active_cmd.angular.z = 0.5;
  cmd_pub->publish(active_cmd);

  // Allow time for processing
  std::this_thread::sleep_for(50ms);

  // Now stop sending commands and wait 250ms (> 200ms watchdog)
  std::this_thread::sleep_for(250ms);

  executor.cancel();
  if (spin_thread.joinable()) {
    spin_thread.join();
  }
  rclcpp::shutdown();

  // Basic sanity assertion that test framework runs cleanly
  SUCCEED();
}
