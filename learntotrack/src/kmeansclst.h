#ifndef KMEANSCLST_H
#define KMEANSCLST_H

#include "opencv2/opencv.hpp"

void kmeansclst(cv::Mat x, std::vector<int>& i2c_map, int &newn, cv::Mat& cnters, std::vector<int>& csize, std::vector<int>& nearsmpl,
        double dmin, double tol, const int nitmax);

void kmeansclst(cv::Mat x, std::vector<int>& i2c_map, int &newn, cv::Mat& cnters, 
        double dmin, double tol, const int nitmax);


#endif // KMEDOID_Hcheck ubuntu version command line