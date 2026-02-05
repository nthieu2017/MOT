#ifndef DATALOAD_CONTEXT_H
#define DATALOAD_CONTEXT_H

#include "opencv2/opencv.hpp"

void split_im2contexts(cv::Mat im, std::vector<std::vector<float>>& patches, int outheight, int outwidth, 
                       std::vector<cv::Mat>& imcontexts, std::vector<std::vector<std::vector<float>>>& boxes);

#endif