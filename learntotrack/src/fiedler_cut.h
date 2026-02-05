#ifndef FIEDLER_CUT_H
#define FIEDLER_CUT_H

#include "opencv2/opencv.hpp"

cv::Mat graph_laplacian(cv::Mat W_adj, int normalize, std::vector<double>& Dinvsqrt, double eps = 1e-15);

cv::Mat dis2adj_invert(cv::Mat dys, const double dmax);

//if normalize = 0: unnormalized
//if normalize = 1: Shi & Malik 2001
//if normalize = 2: Ng, Jordan, and Weiss (2002)
void graph_eigenvectors(cv::Mat W_adj, cv::Mat& KeigenVals, cv::Mat& KeigenVecs, int K, int normalize, double eps = 1e-15);

// input:
//      dys: distance matrix. Distances that are greater than rmax are treated as non-adjacent
//      fiedler_thr: threshold on the Fiedler vector,
//                   if fiedler_thr<0, a threshold is automatically estimated by k-means with k=2
//      the algorithm will keep perform binary splits until the hausdorff distance between the clusters exceeds rmax
void fiedler_cut(cv::Mat dys, std::vector<int>& i2c_map, int &kk, double rmax,  double fiedler_thr=-1, int normalize=1, double dmax = -1);


#endif // FIEDLER_CUT_H