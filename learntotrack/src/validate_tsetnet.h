#ifndef VALIDATE_TSENET_H
#define VALIDATE_TSENET_H

#include "tsetnet.h"
#include "perfeval.h"

void traintracksetnet(QJsonObject root);
std::shared_ptr<torch::optim::Optimizer> create_optimizer(std::shared_ptr<torch::nn::Module> snet, float learning_rate, std::string Optim);
bool change_learning_rate(std::shared_ptr<torch::optim::Optimizer> optimizer, float& learning_rate, std::string Optim);

void validatetracksetnet(QJsonObject root, int seed);
void validatetracksetnet_ensemble(QJsonObject root, int seed);
void set_seed(int m);
void update_mAP(cv::Mat dismat, std::vector<float>& ytest, std::vector<int>& mapx, double& ap, int& perfct, int& nap);
void visualize_track_clusters(std::vector<float>& xin, const int indim, std::vector<int> mapx, std::vector<int> i2c_map, int n_clusters,
                              cv::Mat dys, std::vector<int> labin, std::set<int>& selected_objects, double timestep, double normimsize,
                              std::string cluterimfile = "clusters.png", std::string gtimfile = "groundtruth.png",
                              std::string plot3dfile="track3d.txt", std::string distfile="dist.txt" );

void test_tsetnet(std::shared_ptr<TSetNet> snet, int multigpu, int batchsize, 
                  std::vector<std::vector<float>>& xtest, std::vector<std::vector<float>>& ytest_full, std::vector<std::string>& testbinfiles,
                     TrackingPerformanceStats& trPSt,  float& ap, float& perfct,  float&successrate,
                  std::vector<int>& worst_idx, std::string metric_learning_method, bool showprogress);

#endif //VALIDATE_TSENET_H