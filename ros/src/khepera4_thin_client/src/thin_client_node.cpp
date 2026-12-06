#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <sensor_msgs/msg/laser_scan.hpp>
#include <chrono>
#include <algorithm>

using namespace std::chrono_literals;

class Khepera4ThinClient : public rclcpp::Node
{
public:
  Khepera4ThinClient()
  : Node("khepera4_thin_client"),
    last_cmd_time_(this->now()),
    ir0_obstacle_(false),
    ir7_obstacle_(false)
  {
    this->declare_parameter<double>("watchdog_timeout_ms", 200.0);
    this->declare_parameter<double>("bumper_threshold_m", 0.05);
    this->declare_parameter<double>("control_rate_hz", 50.0);

    watchdog_timeout_ms_ = this->get_parameter("watchdog_timeout_ms").as_double();
    bumper_threshold_m_ = this->get_parameter("bumper_threshold_m").as_double();
    double control_rate_hz = this->get_parameter("control_rate_hz").as_double();

    // Zero-allocation preallocated message buffers
    current_cmd_.linear.x = 0.0;
    current_cmd_.linear.y = 0.0;
    current_cmd_.linear.z = 0.0;
    current_cmd_.angular.x = 0.0;
    current_cmd_.angular.y = 0.0;
    current_cmd_.angular.z = 0.0;

    safe_cmd_ = current_cmd_;

    // Subscribers: cmd_vel input from planner/traffic manager
    sub_cmd_ = this->create_subscription<geometry_msgs::msg::Twist>(
      "cmd_vel_in", 10,
      std::bind(&Khepera4ThinClient::cmdCallback, this, std::placeholders::_1));

    // Front sensor subscribers for virtual bumper (tracked independently)
    sub_front_ir_ = this->create_subscription<sensor_msgs::msg::LaserScan>(
      "ir_0/scan", rclcpp::SensorDataQoS(),
      [this](const sensor_msgs::msg::LaserScan::SharedPtr msg) {
        bool obs = false;
        for (float r : msg->ranges) {
          if (r >= msg->range_min && r <= msg->range_max && r < bumper_threshold_m_) {
            obs = true;
            break;
          }
        }
        ir0_obstacle_ = obs;
      });

    sub_front_ir_alt_ = this->create_subscription<sensor_msgs::msg::LaserScan>(
      "ir_7/scan", rclcpp::SensorDataQoS(),
      [this](const sensor_msgs::msg::LaserScan::SharedPtr msg) {
        bool obs = false;
        for (float r : msg->ranges) {
          if (r >= msg->range_min && r <= msg->range_max && r < bumper_threshold_m_) {
            obs = true;
            break;
          }
        }
        ir7_obstacle_ = obs;
      });

    // Publisher to Gazebo / hardware
    pub_cmd_ = this->create_publisher<geometry_msgs::msg::Twist>("cmd_vel", 10);

    auto timer_period = std::chrono::duration<double>(1.0 / control_rate_hz);
    timer_ = this->create_wall_timer(
      std::chrono::duration_cast<std::chrono::nanoseconds>(timer_period),
      std::bind(&Khepera4ThinClient::controlLoop, this));

    RCLCPP_INFO(this->get_logger(),
      "Khepera4 Thin Client initialized (Watchdog: %.1f ms, Bumper threshold: %.2f m)",
      watchdog_timeout_ms_, bumper_threshold_m_);
  }

private:
  void cmdCallback(const geometry_msgs::msg::Twist::SharedPtr msg)
  {
    current_cmd_ = *msg;
    last_cmd_time_ = this->now();
  }

  void controlLoop()
  {
    auto now = this->now();
    double elapsed_ms = (now - last_cmd_time_).seconds() * 1000.0;

    // 1. Enforce 200ms Dead-man Watchdog
    if (elapsed_ms > watchdog_timeout_ms_) {
      safe_cmd_.linear.x = 0.0;
      safe_cmd_.angular.z = 0.0;
    } else {
      safe_cmd_ = current_cmd_;

      // 2. Enforce Virtual Bumper: clamp positive forward linear velocity if obstacle detected
      bool obstacle = ir0_obstacle_ || ir7_obstacle_;
      if (obstacle && safe_cmd_.linear.x > 0.0) {
        safe_cmd_.linear.x = 0.0;
        // Apply glance rotation if stalled directly facing an obstacle
        if (std::abs(safe_cmd_.angular.z) < 0.2) {
          safe_cmd_.angular.z = ir0_obstacle_ ? -0.4 : 0.4;
        }
      }
    }

    pub_cmd_->publish(safe_cmd_);
  }

  double watchdog_timeout_ms_;
  double bumper_threshold_m_;
  rclcpp::Time last_cmd_time_;
  bool ir0_obstacle_;
  bool ir7_obstacle_;

  geometry_msgs::msg::Twist current_cmd_;
  geometry_msgs::msg::Twist safe_cmd_;

  rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr sub_cmd_;
  rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr sub_front_ir_;
  rclcpp::Subscription<sensor_msgs::msg::LaserScan>::SharedPtr sub_front_ir_alt_;
  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr pub_cmd_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<Khepera4ThinClient>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
