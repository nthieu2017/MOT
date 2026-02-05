#ifndef STOER_WAGNER_H
#define STOER_WAGNER_H

#include "opencv2/opencv.hpp"

int stoer_wagner(cv::Mat dys, std::vector<int>& i2c_map, int &kk,  double rmax, double dmax=-1);


#endif // STOER_WAGNER_H