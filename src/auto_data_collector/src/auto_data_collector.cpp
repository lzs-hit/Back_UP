#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <geometry_msgs/msg/pose.hpp>
#include <std_msgs/msg/int32.hpp>
#include <cv_bridge/cv_bridge.h>
#include <opencv2/opencv.hpp>
#include <filesystem>
#include <json/json.h>
#include <fstream>
#include <ctime>
#include <memory>
#include <random>

using namespace std::chrono_literals;

class AutoDataCollector : public rclcpp::Node
{
public:
    AutoDataCollector() : Node("auto_data_collector"), gen_(rd_())
    {
        // 参数声明
        this->declare_parameter("data_dir", "training_data");
        this->declare_parameter("samples_per_pose", 5);
        this->declare_parameter("collect_interval_ms", 2000);
        this->declare_parameter("num_positions", 20);
        this->declare_parameter("debug_mode", true);
        
        data_dir_ = this->get_parameter("data_dir").as_string();
        samples_per_pose_ = this->get_parameter("samples_per_pose").as_int();
        collect_interval_ms_ = this->get_parameter("collect_interval_ms").as_int();
        num_positions_ = this->get_parameter("num_positions").as_int();
        debug_mode_ = this->get_parameter("debug_mode").as_bool();
        
        // 创建数据目录
        std::filesystem::create_directories(data_dir_);
        for (int i = 1; i <= 5; i++) {
            std::filesystem::create_directories(data_dir_ + "/armor_" + std::to_string(i));
        }
        
        if (debug_mode_) {
            std::filesystem::create_directories(data_dir_ + "/debug");
        }
        
        // 订阅者
        image_sub_ = this->create_subscription<sensor_msgs::msg::Image>(
            "/camera/image_raw", 10,
            std::bind(&AutoDataCollector::image_callback, this, std::placeholders::_1));
        
        // 发布者 - 使用仿真环境实际订阅的话题
        pose_pub_ = this->create_publisher<geometry_msgs::msg::Pose>("/pose", 10);
        type_pub_ = this->create_publisher<std_msgs::msg::Int32>("/type", 10);
        
        // 初始化元数据
        init_metadata();
        
        // 定时器 - 控制位置切换
        timer_ = this->create_wall_timer(
            std::chrono::milliseconds(collect_interval_ms_),
            std::bind(&AutoDataCollector::timer_callback, this));
        
        // 生成训练位置
        generate_training_positions();
        
        RCLCPP_INFO(this->get_logger(), "AutoDataCollector initialized - Using correct topics /pose and /type");
        RCLCPP_INFO(this->get_logger(), "Will save %d samples at each of %zu positions", 
                   samples_per_pose_, training_positions_.size());
    }

private:
    void init_metadata()
    {
        metadata_["total_samples"] = 0;
        metadata_["samples_per_class"] = Json::Value(Json::arrayValue);
        for (int i = 0; i < 5; i++) {
            metadata_["samples_per_class"].append(0);
        }
        metadata_["start_time"] = std::to_string(std::time(nullptr));
        metadata_["description"] = "RM armor images for digit classification training";
        metadata_["collection_mode"] = "Direct image capture - no detection";
    }
    
    void generate_training_positions()
    {
        training_positions_.clear();
        
        // 使用固定的位置序列，确保在视野内
        std::vector<std::vector<float>> fixed_positions = {
            // x, y, z, roll, pitch, yaw
            {0.0, 0.0, 1.5, 0.0, 0.0, 0.0},
            {0.5, 0.0, 1.5, 0.0, 0.0, 0.0},
            {-0.5, 0.0, 1.5, 0.0, 0.0, 0.0},
            {0.0, 0.3, 1.5, 0.0, 0.0, 0.0},
            {0.0, -0.3, 1.5, 0.0, 0.0, 0.0},
            {0.0, 0.0, 1.0, 0.0, 0.0, 0.0},
            {0.0, 0.0, 2.0, 0.0, 0.0, 0.0},
            {0.3, 0.3, 1.5, 0.0, 0.0, 0.0},
            {-0.3, -0.3, 1.5, 0.0, 0.0, 0.0},
            {0.3, -0.3, 1.5, 0.0, 0.0, 0.0},
            // 添加一些旋转角度
            {0.0, 0.0, 1.5, 0.0, 0.0, 0.785}, // 45度
            {0.0, 0.0, 1.5, 0.0, 0.0, 1.57},  // 90度
            {0.0, 0.0, 1.5, 0.0, 0.0, 2.356}, // 135度
            {0.0, 0.0, 1.5, 0.0, 0.0, 3.14},  // 180度
        };
        
        // 为每个位置分配装甲板编号
        size_t num_poses = std::min(fixed_positions.size(), static_cast<size_t>(num_positions_));
        for (size_t i = 0; i < num_poses; i++) {
            TrainingPose pose;
            pose.x = fixed_positions[i][0];
            pose.y = fixed_positions[i][1];
            pose.z = fixed_positions[i][2];
            pose.roll = fixed_positions[i][3];
            pose.pitch = fixed_positions[i][4];
            pose.yaw = fixed_positions[i][5];
            pose.armor_number = (i % 5) + 1; // 循环1-5
            
            training_positions_.push_back(pose);
            
            RCLCPP_INFO(this->get_logger(), "Position %zu: (%.1f, %.1f, %.1f) - Armor %d", 
                       i + 1, pose.x, pose.y, pose.z, pose.armor_number);
        }
        
        RCLCPP_INFO(this->get_logger(), "Generated %zu training positions", training_positions_.size());
    }
    
    geometry_msgs::msg::Quaternion euler_to_quaternion(double roll, double pitch, double yaw)
    {
        geometry_msgs::msg::Quaternion q;
        
        double cy = cos(yaw * 0.5);
        double sy = sin(yaw * 0.5);
        double cp = cos(pitch * 0.5);
        double sp = sin(pitch * 0.5);
        double cr = cos(roll * 0.5);
        double sr = sin(roll * 0.5);
        
        q.w = cr * cp * cy + sr * sp * sy;
        q.x = sr * cp * cy - cr * sp * sy;
        q.y = cr * sp * cy + sr * cp * sy;
        q.z = cr * cp * sy - sr * sp * cy;
        
        return q;
    }
    
    void timer_callback()
    {
        if (training_positions_.empty()) return;
        
        // 检查是否需要切换到下一个位置
        if (samples_at_current_pose_ >= samples_per_pose_) {
            current_pose_index_ = (current_pose_index_ + 1) % training_positions_.size();
            samples_at_current_pose_ = 0;
            
            const auto& new_pose = training_positions_[current_pose_index_];
            RCLCPP_INFO(this->get_logger(), "=== MOVING to Position %zu/%zu ===", 
                       current_pose_index_ + 1, training_positions_.size());
            RCLCPP_INFO(this->get_logger(), "Location: (%.2f, %.2f, %.2f)", new_pose.x, new_pose.y, new_pose.z);
            RCLCPP_INFO(this->get_logger(), "Rotation: (%.2f, %.2f, %.2f)", new_pose.roll, new_pose.pitch, new_pose.yaw);
            RCLCPP_INFO(this->get_logger(), "Armor Number: %d", new_pose.armor_number);
            
            // 每完成一轮保存元数据
            if (current_pose_index_ == 0) {
                save_metadata();
            }
        }
        
        const auto& current_pose = training_positions_[current_pose_index_];
        
        // 发布装甲板位置到正确的话题
        auto pose_msg = geometry_msgs::msg::Pose();
        pose_msg.position.x = current_pose.x;
        pose_msg.position.y = current_pose.y;
        pose_msg.position.z = current_pose.z;
        
        // 设置方向
        pose_msg.orientation = euler_to_quaternion(
            current_pose.roll, current_pose.pitch, current_pose.yaw);
        
        pose_pub_->publish(pose_msg);
        
        // 发布装甲板类型（数字）到正确的话题
        auto type_msg = std_msgs::msg::Int32();
        type_msg.data = current_pose.armor_number;
        type_pub_->publish(type_msg);
        
        samples_at_current_pose_++;
        
        RCLCPP_INFO(this->get_logger(), "Waiting for image capture %d/%d at position %zu", 
                   samples_at_current_pose_, samples_per_pose_, current_pose_index_ + 1);
    }
    
    void image_callback(const sensor_msgs::msg::Image::SharedPtr msg)
    {
        if (training_positions_.empty()) return;
        
        try {
            cv_bridge::CvImagePtr cv_ptr = cv_bridge::toCvCopy(msg, "bgr8");
            cv::Mat image = cv_ptr->image;
            
            const auto& current_pose = training_positions_[current_pose_index_];
            int armor_number = current_pose.armor_number;
            
            // 直接保存完整图像 - 不进行任何检测！
            save_armor_image(image, armor_number);
            
            RCLCPP_INFO(this->get_logger(), "✓ Saved armor %d image %d/%d", 
                       armor_number, samples_at_current_pose_, samples_per_pose_);
            
        } catch (const cv_bridge::Exception& e) {
            RCLCPP_ERROR(this->get_logger(), "cv_bridge exception: %s", e.what());
        }
    }
    
    void save_armor_image(const cv::Mat& image, int armor_number)
    {
        std::string class_dir = data_dir_ + "/armor_" + std::to_string(armor_number);
        std::string filename = class_dir + "/sample_" + 
                              std::to_string(metadata_["total_samples"].asInt()) + ".png";
        
        if (cv::imwrite(filename, image)) {
            metadata_["total_samples"] = metadata_["total_samples"].asInt() + 1;
            
            // 更新对应类别的计数
            int current_count = metadata_["samples_per_class"][armor_number - 1].asInt();
            metadata_["samples_per_class"][armor_number - 1] = current_count + 1;
            
            // 每10个样本保存一次元数据
            if (metadata_["total_samples"].asInt() % 10 == 0) {
                save_metadata();
            }
        } else {
            RCLCPP_ERROR(this->get_logger(), "Failed to save image: %s", filename.c_str());
        }
    }
    
    void save_metadata()
    {
        std::string metadata_file = data_dir_ + "/metadata.json";
        std::ofstream file(metadata_file);
        if (file.is_open()) {
            Json::StreamWriterBuilder writer;
            writer["indentation"] = "  ";
            std::string json_string = Json::writeString(writer, metadata_);
            file << json_string;
            file.close();
            RCLCPP_INFO(this->get_logger(), "Metadata saved: %d total samples", metadata_["total_samples"].asInt());
        }
    }
    
    struct TrainingPose {
        float x, y, z;
        float roll, pitch, yaw;
        int armor_number;
    };
    
    // 成员变量
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
    rclcpp::Publisher<geometry_msgs::msg::Pose>::SharedPtr pose_pub_;
    rclcpp::Publisher<std_msgs::msg::Int32>::SharedPtr type_pub_;
    rclcpp::TimerBase::SharedPtr timer_;
    
    std::string data_dir_;
    int samples_per_pose_;
    int collect_interval_ms_;
    int num_positions_;
    bool debug_mode_;
    
    std::vector<TrainingPose> training_positions_;
    size_t current_pose_index_ = 0;
    int samples_at_current_pose_ = 0;
    
    Json::Value metadata_;
    
    std::random_device rd_;
    std::mt19937 gen_;
};

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<AutoDataCollector>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}
