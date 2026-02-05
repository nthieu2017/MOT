#ifndef SIAMESESIM_H
#define SIAMESESIM_H

#include "opencv2/opencv.hpp"
#include "ttrack.h"

class SiameseFeature : public VisFeature
{
public:
    std::vector<std::vector<float>> sf;
    std::vector<cv::Mat> temps;
    std::vector<int> ws;
    std::vector<float> dmins;

    virtual VisFeaturePtr clone() const
    {
        std::shared_ptr<SiameseFeature> bp(new SiameseFeature);
        *bp = *this;

        return  bp;
    }
};

std::string SiameseFeatureName();
bool SetSiameseModel(std::string SMfeaturename);
int SiameseDim();

//void get_siamese_features(const cv::Mat& im, std::vector<float>& ft);
void get_siamese_features_imvec(const std::vector<cv::Mat>& ims, std::vector<std::vector<float>>& ft);
void compute_siamese_features_for_impatches(cv::Mat im, std::vector<TPosition>& tps);

void siamese_sim_batch(std::vector<std::vector<float>*>& fvec1, std::vector<std::vector<float>*>& fvec2,
                       std::vector<float>& fsim);

double minSiameseDis(std::shared_ptr<SiameseFeature> track_f, std::shared_ptr<SiameseFeature> pos_f,  int& imin);


#endif // SIAMESESIM_H