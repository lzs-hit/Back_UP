#include <opencv2/opencv.hpp>
#include <random>
#include <vector>
#include <string>
#include <memory>
#include <cmath>
#include <iostream>
#include <sys/stat.h>  // 用于创建目录

class DigitDatasetGenerator {
public:
    DigitDatasetGenerator() : gen_(rd_()) {
        // 创建输出目录 - 生成0-9所有数字
        create_directory("number_data");
        for (int i = 0; i <= 9; i++) {
            create_directory("number_data/" + std::to_string(i));
        }
    }

    void generate_dataset(int samples_per_digit = 500) {
        std::cout << "开始生成数字数据集..." << std::endl;
        std::cout << "生成数字 0-9，每个数字 " << samples_per_digit << " 张图片" << std::endl;
        std::cout << "输出目录: number_data/" << std::endl;

        for (int digit = 0; digit <= 9; digit++) {
            std::cout << "\n生成数字 " << digit << " 的图片..." << std::endl;
            
            for (int i = 0; i < samples_per_digit; i++) {
                cv::Mat digit_image = generate_digit_image(digit);
                std::string filename = "number_data/" + std::to_string(digit) + 
                                      "/digit_" + std::to_string(digit) + "_" + 
                                      std::to_string(i) + ".png";
                cv::imwrite(filename, digit_image);
                
                if (i % 100 == 0) {
                    std::cout << "已生成 " << digit << " 的第 " << i << " 张图片" << std::endl;
                }
            }
        }
        
        std::cout << "\n数据集生成完成！" << std::endl;
        std::cout << "总计生成 " << (10 * samples_per_digit) << " 张图片" << std::endl;
        std::cout << "数据保存在: number_data/" << std::endl;
        std::cout << "目录结构:" << std::endl;
        std::cout << "number_data/" << std::endl;
        for (int i = 0; i <= 9; i++) {
            std::cout << "  ├── " << i << "/" << std::endl;
        }
    }

protected:
    // 创建目录的兼容方法
    bool create_directory(const std::string& path) {
        struct stat info;
        if (stat(path.c_str(), &info) != 0) {
            // 目录不存在，创建它
            #if defined(_WIN32)
                return _mkdir(path.c_str()) == 0;
            #else
                return mkdir(path.c_str(), 0755) == 0;
            #endif
        } else if (info.st_mode & S_IFDIR) {
            // 目录已存在
            return true;
        } else {
            // 路径存在但不是目录
            return false;
        }
    }

    virtual cv::Mat generate_digit_image(int digit) {
        // 创建黑色背景
        cv::Mat image(128, 128, CV_8UC3, cv::Scalar(0, 0, 0));
        
        // 随机选择字体
        std::vector<int> fonts = {
            cv::FONT_HERSHEY_SIMPLEX,
            cv::FONT_HERSHEY_DUPLEX,
            cv::FONT_HERSHEY_COMPLEX,
            cv::FONT_HERSHEY_TRIPLEX
        };
        int font = fonts[std::uniform_int_distribution<>(0, fonts.size()-1)(gen_)];
        
        // 随机字体大小和厚度
        double font_scale = std::uniform_real_distribution<>(2.0, 4.0)(gen_);
        int thickness = std::uniform_int_distribution<>(2, 5)(gen_);
        
        // 在图像中心绘制数字
        std::string digit_text = std::to_string(digit);
        cv::Size text_size = cv::getTextSize(digit_text, font, font_scale, thickness, nullptr);
        
        cv::Point text_org(
            (image.cols - text_size.width) / 2,
            (image.rows + text_size.height) / 2
        );
        
        // 绘制白色数字
        cv::putText(image, digit_text, text_org, font, font_scale, 
                   cv::Scalar(255, 255, 255), thickness, cv::LINE_AA);
        
        // 应用随机变换来增加多样性
        image = apply_random_transforms(image);
        
        return image;
    }
    
    cv::Mat apply_random_transforms(const cv::Mat& image) {
        cv::Mat transformed = image.clone();
        
        // 随机旋转
        double angle = std::uniform_real_distribution<>(-30.0, 30.0)(gen_);
        cv::Point2f center(transformed.cols/2.0, transformed.rows/2.0);
        cv::Mat rotation_matrix = cv::getRotationMatrix2D(center, angle, 1.0);
        cv::warpAffine(transformed, transformed, rotation_matrix, transformed.size());
        
        // 随机缩放
        double scale = std::uniform_real_distribution<>(0.8, 1.2)(gen_);
        cv::resize(transformed, transformed, cv::Size(), scale, scale);
        
        // 如果缩放后尺寸变化，调整到原尺寸
        if (transformed.cols != image.cols || transformed.rows != image.rows) {
            cv::Mat resized;
            cv::resize(transformed, resized, image.size());
            transformed = resized;
        }
        
        // 随机平移
        int translate_x = std::uniform_int_distribution<>(-10, 10)(gen_);
        int translate_y = std::uniform_int_distribution<>(-10, 10)(gen_);
        cv::Mat translation_matrix = (cv::Mat_<double>(2,3) << 1, 0, translate_x, 0, 1, translate_y);
        cv::warpAffine(transformed, transformed, translation_matrix, transformed.size());
        
        // 添加高斯噪声
        cv::Mat noise(transformed.size(), transformed.type());
        cv::randn(noise, 0, std::uniform_real_distribution<>(1.0, 5.0)(gen_));
        transformed += noise;
        
        // 随机亮度变化
        double alpha = std::uniform_real_distribution<>(0.7, 1.3)(gen_);
        transformed.convertTo(transformed, -1, alpha, 0);
        
        // 随机模糊
        if (std::uniform_real_distribution<>(0.0, 1.0)(gen_) < 0.3) {
            int kernel_size = std::uniform_int_distribution<>(1, 3)(gen_) * 2 + 1;
            cv::GaussianBlur(transformed, transformed, cv::Size(kernel_size, kernel_size), 0);
        }
        
        return transformed;
    }
    
    std::random_device rd_;
    std::mt19937 gen_;
};

// 更高级的版本：模拟机甲大师装甲板样式
class ArmorStyleDigitGenerator : public DigitDatasetGenerator {
protected:
    cv::Mat generate_digit_image(int digit) override {
        // 创建黑色背景（模拟装甲板）
        cv::Mat image(128, 128, CV_8UC3, cv::Scalar(0, 0, 0));
        
        // 添加红色灯条（机甲大师装甲板特征）
        add_red_lights(image);
        
        // 绘制数字
        std::string digit_text = std::to_string(digit);
        
        // 使用更像机甲大师的字体
        int font = cv::FONT_HERSHEY_SIMPLEX;
        double font_scale = std::uniform_real_distribution<>(2.5, 3.5)(gen_);
        int thickness = std::uniform_int_distribution<>(3, 6)(gen_);
        
        cv::Size text_size = cv::getTextSize(digit_text, font, font_scale, thickness, nullptr);
        cv::Point text_org(
            (image.cols - text_size.width) / 2,
            (image.rows + text_size.height) / 2
        );
        
        // 绘制白色数字
        cv::putText(image, digit_text, text_org, font, font_scale, 
                   cv::Scalar(255, 255, 255), thickness, cv::LINE_AA);
        
        // 应用随机变换
        cv::Mat transformed = apply_random_transforms(image);
        
        return transformed;
    }
    
private:
    void add_red_lights(cv::Mat& image) {
        // 在两侧添加红色矩形模拟灯条
        int light_width = std::uniform_int_distribution<>(8, 15)(gen_);
        int light_height = std::uniform_int_distribution<>(40, 60)(gen_);
        
        // 左侧灯条
        cv::Point left_top(10, (image.rows - light_height) / 2);
        cv::Point left_bottom(left_top.x + light_width, left_top.y + light_height);
        cv::rectangle(image, left_top, left_bottom, cv::Scalar(0, 0, 255), -1); // 红色填充
        
        // 右侧灯条
        cv::Point right_top(image.cols - 10 - light_width, (image.rows - light_height) / 2);
        cv::Point right_bottom(right_top.x + light_width, right_top.y + light_height);
        cv::rectangle(image, right_top, right_bottom, cv::Scalar(0, 0, 255), -1); // 红色填充
        
        // 随机灯条亮度
        if (std::uniform_real_distribution<>(0.0, 1.0)(gen_) < 0.7) {
            // 模拟灯条发光效果
            cv::Mat lights_roi = image(cv::Rect(left_top.x, left_top.y, light_width, light_height));
            lights_roi += cv::Scalar(0, 0, 50); // 增加红色亮度
            
            lights_roi = image(cv::Rect(right_top.x, right_top.y, light_width, light_height));
            lights_roi += cv::Scalar(0, 0, 50);
        }
    }
};

int main() {
    std::cout << "选择生成模式：" << std::endl;
    std::cout << "1. 简单数字生成（纯黑底白字）" << std::endl;
    std::cout << "2. 装甲板样式数字生成（带红色灯条）" << std::endl;
    std::cout << "请输入选择 (1 或 2): ";
    
    int choice;
    std::cin >> choice;
    
    if (choice == 1) {
        DigitDatasetGenerator generator;
        generator.generate_dataset(500);
    } else if (choice == 2) {
        ArmorStyleDigitGenerator generator;
        generator.generate_dataset(500);
    } else {
        std::cout << "无效选择，使用默认模式..." << std::endl;
        DigitDatasetGenerator generator;
        generator.generate_dataset(500);
    }
    
    return 0;
}
