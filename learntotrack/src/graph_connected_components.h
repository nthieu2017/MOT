#ifndef graph_connected_components_H
#define graph_connected_components_H

#include "opencv2/opencv.hpp"

int graph_connected_components(cv::Mat dys, std::vector<int>& i2c_map, double rmax);

#endif // graph_connected_components_H