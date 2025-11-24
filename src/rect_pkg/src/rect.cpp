#include <cv_bridge/cv_bridge.h>

#include <cmath>
#include <geometry_msgs/msg/point.hpp>
#include <memory>
#include <opencv2/core.hpp>
#include <opencv2/opencv.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp/timer.hpp>
#include <referee_pkg/msg/multi_object.hpp>
#include <referee_pkg/msg/object.hpp>
#include <sensor_msgs/image_encodings.hpp>
#include <std_msgs/msg/header.hpp>

#include "sensor_msgs/msg/image.hpp"

using namespace std;
using namespace rclcpp;
using namespace cv;

class RectNode : public rclcpp::Node {
 public:
  RectNode(string name) : Node(name) {
    RCLCPP_INFO(this->get_logger(), "Initializing RectNode");

    Image_sub = this->create_subscription<sensor_msgs::msg::Image>(
        "/camera/image_raw", 10,
        bind(&RectNode::callback_camera, this, std::placeholders::_1));

    Target_pub = this->create_publisher<referee_pkg::msg::MultiObject>(
        "/vision/target", 10);

    cv::namedWindow("Detection Result", cv::WINDOW_AUTOSIZE);

    RCLCPP_INFO(this->get_logger(), "RectNode initialized successfully");
  }

  ~RectNode() { cv::destroyWindow("Detection Result"); }

 private:
  void callback_camera(sensor_msgs::msg::Image::SharedPtr msg);
  vector<Point2f> sortQuadrilateralPoints(vector<Point2f> points);
  vector<Point2f> sortRectanglePoints(vector<Point2f> points);

  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr Image_sub;
  rclcpp::Publisher<referee_pkg::msg::MultiObject>::SharedPtr Target_pub;
  vector<Point2f> Point_V;
};

int main(int argc, char **argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<RectNode>("RectNode");
  RCLCPP_INFO(node->get_logger(), "Starting RectNode");
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}

vector<Point2f> RectNode::sortRectanglePoints(vector<Point2f> points) {
    if (points.size() != 4) {
        RCLCPP_WARN(this->get_logger(), 
                   "sortRectanglePoints: 输入点数量不是4个，实际有 %zu 个点", 
                   points.size());
        return points;
    }

    // 计算中心点
    Point2f center(0, 0);
    for (const auto& p : points) {
        center.x += p.x;
        center.y += p.y;
    }
    center.x /= 4;
    center.y /= 4;

    // 按照相对于中心点的角度排序
    vector<pair<float, Point2f>> angle_points;
    for (const auto& p : points) {
        float angle = atan2(p.y - center.y, p.x - center.x);
        angle_points.push_back(make_pair(angle, p));
    }

    // 按角度排序
    sort(angle_points.begin(), angle_points.end(), 
         [](const pair<float, Point2f>& a, const pair<float, Point2f>& b) {
             return a.first < b.first;
         });

    // 提取排序后的点
    vector<Point2f> sorted_points;
    for (const auto& ap : angle_points) {
        sorted_points.push_back(ap.second);
    }

    // 确保顺序是：左上、右上、右下、左下
    // 找到y最小的两个点（上边）
    vector<Point2f> top_points, bottom_points;
    for (const auto& p : sorted_points) {
        if (p.y < center.y) {
            top_points.push_back(p);
        } else {
            bottom_points.push_back(p);
        }
    }

    // 对上下两部分分别按x排序
    sort(top_points.begin(), top_points.end(), 
         [](const Point2f& a, const Point2f& b) { return a.x < b.x; });
    sort(bottom_points.begin(), bottom_points.end(), 
         [](const Point2f& a, const Point2f& b) { return a.x > b.x; }); // 右下应该在左下右边

    // 组合结果：左上、右上、右下、左下
    vector<Point2f> result;
    if (top_points.size() == 2) {
        result.push_back(top_points[0]); // 左上
        result.push_back(top_points[1]); // 右上
    }
    if (bottom_points.size() == 2) {
        result.push_back(bottom_points[0]); // 右下
        result.push_back(bottom_points[1]); // 左下
    }

    // 如果上下部分划分不成功，回退到角度排序
    if (result.size() != 4) {
        RCLCPP_WARN(this->get_logger(), "使用角度排序作为备选方案");
        return sorted_points;
    }

    return result;
}


// vector<Point2f> RectNode::sortQuadrilateralPoints(vector<Point2f> points) {
//     if (points.size() != 4) {
//         RCLCPP_WARN(rclcpp::get_logger("RectNode"), 
//                    "sortQuadrilateralPoints: 输入点数量不是4个，实际有 %zu 个点", 
//                    points.size());
//         return points;
//     }

//     // 方法1：基于x+y和x-y的排序（推荐，更稳定）
//     vector<Point2f> sorted_points(4);
    
//     // 计算每个点的 x+y 和 x-y
//     vector<float> sum_xy, diff_xy;
//     for (const auto& p : points) {
//         sum_xy.push_back(p.x + p.y);
//         diff_xy.push_back(p.x - p.y);
//     }
    
//     // 找到四个特殊点：
//     // 左上角：x+y最小
//     // 右下角：x+y最大  
//     // 右上角：x-y最小
//     // 左下角：x-y最大
    
//     // 左上角 (x+y最小)
//     auto min_sum = min_element(sum_xy.begin(), sum_xy.end());
//     int tl_index = distance(sum_xy.begin(), min_sum);
//     sorted_points[3] = points[tl_index];
    
//     // 右下角 (x+y最大)
//     auto max_sum = max_element(sum_xy.begin(), sum_xy.end());
//     int br_index = distance(sum_xy.begin(), max_sum);
//     sorted_points[1] = points[br_index];
    
//     // 右上角 (x-y最小)
//     auto min_diff = min_element(diff_xy.begin(), diff_xy.end());
//     int tr_index = distance(diff_xy.begin(), min_diff);
//     sorted_points[0] = points[tr_index];
    
//     // 左下角 (x-y最大)
//     auto max_diff = max_element(diff_xy.begin(), diff_xy.end());
//     int bl_index = distance(diff_xy.begin(), max_diff);
//     sorted_points[2] = points[bl_index];
    
//     return sorted_points;
// }



void RectNode::callback_camera(sensor_msgs::msg::Image::SharedPtr msg) {
  try {
    // 图像转换
    cv_bridge::CvImagePtr cv_ptr;

    if (msg->encoding == "rgb8" || msg->encoding == "R8G8B8") {
      cv::Mat image(msg->height, msg->width, CV_8UC3,
                    const_cast<unsigned char *>(msg->data.data()));
      cv::Mat bgr_image;
      cv::cvtColor(image, bgr_image, cv::COLOR_RGB2BGR);
      cv_ptr = std::make_shared<cv_bridge::CvImage>();
      cv_ptr->header = msg->header;
      cv_ptr->encoding = "bgr8";
      cv_ptr->image = bgr_image;
    } else {
      cv_ptr = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::BGR8);
    }

    cv::Mat image = cv_ptr->image;

    if (image.empty()) {
      RCLCPP_WARN(this->get_logger(), "Received empty image");
      return;
    }

    // 创建结果图像
    cv::Mat result_image = image.clone();

    // 转换到 HSV 空间
    cv::Mat hsv;
    cv::cvtColor(image, hsv, cv::COLOR_BGR2HSV);

    // 青色检测
    cv::Mat mask;
    cv::inRange(hsv, cv::Scalar(85, 120, 70), cv::Scalar(105, 255, 255), mask);

    // 适度的形态学操作
    cv::Mat kernel =
        cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5));
    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, kernel);
    cv::morphologyEx(mask, mask, cv::MORPH_OPEN, kernel);

    // 找轮廓
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL,
                     cv::CHAIN_APPROX_SIMPLE);

    Point_V.clear();
    int valid_rects = 0;

    // vector<vector<Point>>conPoly(contours.size());
    // vector<Rect>boundRect(contours.size());
    // vector<Point>tl(contours.size());
    // vector<Point>br(contours.size());
    // vector<Point>tr(contours.size());
    // vector<Point>bl(contours.size());

    for (size_t i = 0; i < contours.size(); i++) {
      double area = cv::contourArea(contours[i]);
      if (area < 0) continue;

    //检测矩形
    vector<Point> approx;
    float peri=arcLength(contours[i],true);
    approxPolyDP(contours[i],approx,0.03*peri,true);
        

    // boundRect[i]=boundingRect(conPoly[i]);

    // tl[i]=boundRect[i].tl();
    // br[i]=boundRect[i].br();
    // tr[i]=(Point(br[i].x,tl[i].y));
    // bl[i]=(Point(tl[i].x,br[i].y));

    // int objCor=(int)conPoly[i].size();

    // if (objCor!=4) continue;

    vector<Point2f> corner_points;
        
    if (approx.size() >= 4 && approx.size() <= 6 && isContourConvex(approx)) {
        if(approx.size()==4){
            for(const auto& point : approx){
                corner_points.push_back(Point2f(point.x,point.y));
            }
        }
        else{
            RotatedRect rect=minAreaRect(contours[i]);
            Point2f vertices[4];
            rect.points(vertices);
            
            for (int j=0;j<4;j++){
                corner_points.push_back(vertices[j]);
        }
        corner_points = sortRectanglePoints(corner_points);
    }
        
        // 绘制检测到的矩形

        for (int j = 0; j < 4; j++) {
          line(result_image, corner_points[j], corner_points[(j + 1) % 4],
               Scalar(0, 0, 255), 3);  // 红色边界
        }
        vector<Point> int_points; // 将 Point2f 转换为 Point
        for (const auto& p : corner_points) {
            int_points.push_back(Point(static_cast<int>(p.x), static_cast<int>(p.y)));
        }

// 填充矩形内部（浅绿色）
cv::fillConvexPoly(result_image, int_points, cv::Scalar(113, 254, 137));
// 绘制四个角点
        vector<string> point_names = {"左下", "右下", "右上", "左上"};
        vector<cv::Scalar> point_colors = {
            cv::Scalar(255, 0, 0),    // 蓝色 - 左下
            cv::Scalar(0, 255, 0),    // 绿色 - 右下 
            cv::Scalar(0, 255, 255),  // 黄色 - 右上
            cv::Scalar(255, 0, 255)   // 紫色 - 左上
        };
        for (int j = 0; j < 4; j++) {
        cv::circle(result_image, corner_points[j], 8, point_colors[j], -1);
        cv::circle(result_image, corner_points[j], 8, cv::Scalar(0, 0, 0), 2);
          // 标注序号
          string point_text = to_string(j + 1);
          cv::putText(
              result_image, point_text,
              cv::Point(corner_points[j].x + 10, corner_points[j].y - 10),
              cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 3);
          cv::putText(
              result_image, point_text,
              cv::Point(corner_points[j].x + 10, corner_points[j].y - 10),
              cv::FONT_HERSHEY_SIMPLEX, 0.6, point_colors[j], 2);

          // 添加到发送列表
          Point_V.push_back(corner_points[j]);

          RCLCPP_INFO(this->get_logger(),
                      "Sphere %d, Point %d (%s): (%.1f, %.1f)",
                      valid_rects + 1, j + 1, point_names[j].c_str(),
                      corner_points[j].x, corner_points[ j]. y);
        }

        valid_rects++;
        RCLCPP_INFO(this->get_logger(),
                    "Found rescts");
      }
    }
    

    // 显示结果图像
    cv::imshow("Detection Result", result_image);
    cv::waitKey(1);

    // 创建并发布消息
    referee_pkg::msg::MultiObject msg_object;
    msg_object.header = msg->header;
    msg_object.num_objects = Point_V.size() / 4;

    vector<string> types = {"rect"};

    for (int k = 0; k < msg_object.num_objects; k++) {
      referee_pkg::msg::Object obj;
      obj.target_type = (k < types.size()) ? types[k] : "unknown";

      for (int j = 0; j < 4; j++) {
        int index = 4 * k + j;
        if (index < Point_V.size()) {
          geometry_msgs::msg::Point corner;
          corner.x = Point_V[index].x;
          corner.y = Point_V[index].y;
          corner.z = 0.0;
          obj.corners.push_back(corner);
        }
      }

      msg_object.objects.push_back(obj);
    }

    Target_pub->publish(msg_object);
    RCLCPP_INFO(this->get_logger(), "Published %d rect targets",
                msg_object.num_objects);

  } catch (const cv_bridge::Exception &e) {
    RCLCPP_ERROR(this->get_logger(), "cv_bridge exception: %s", e.what());
  } catch (const std::exception &e) {
    RCLCPP_ERROR(this->get_logger(), "Exception: %s", e.what());
  }
}
