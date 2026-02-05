#ifndef AD_UTILS_H
#define AD_UTILS_H

#include "ttrack.h"
#include "opencv2/opencv.hpp"
#include <QJsonObject>

struct TrackPoint
{
    std::list<TPosition>::iterator ptr;
    TTrack trck;
    int frames_from_begin=0;
};

struct TracksInfoAtTime
{
    std::vector<TrackPoint> tps;                    //list of tracks that are active at this past time
    std::map<int, TrackPoint> id2tckpnt;
    std::string imfile;
    double time;
    cv::Mat motparams;                  //parameters of motion-compensated homography w.r.t to a prior reference fram
    unsigned char model_reset;          //indicating if the reference frame has been reset

    std::vector<TPosition> unlabeled_detects;
};

struct SequenceInfo
{
    std::string groundtruthJSONfolder,  imagefolder;
    std::string simulated_dir, visualize_dir;
    std::map<int,TTrack> track_from_id;
    std::vector<TracksInfoAtTime> frameinfo;
    int imwidth = -1;
    int imheight = -1;
    float msec_per_frame=100;
    int detectcount = 0;                    //total number of detections
    bool movingcamera = false;
    
    double sampling_weight = 1;

    float std_loc=-1, std_size=-1;            //location and size noise
    float p_detect_fail = -1;                      //probability of detection failure
    float p_occ = -1;                        //probability of occlusions    

    bool flipboxes = false;
    bool shiftboxes = false;
};

struct VideoSnapInfo 
{
    int startframe;
    std::shared_ptr<SequenceInfo> segInf;
};

//target appearance features
#define NOAPP_STR "NOAPP"
#define HIST_STR  "Hist"
#define TEMPL_STR "Templ"
#define HISTVP1_STR  "HistVP1"
#define AVINT_STR  "AvInt"
#define AVRGB_STR  "AvRGB"
#define MedRGB_STR  "MedRGB"
#define Medrgb_STR  "Medrgb"
#define AVrgb_STR  "Avrgb"
#define RAWIM64_STR  "RawIm64"
#define Online_RAW224x224_STR "Online_RAW224x224"
std::string appFeatureType();
int appDim();
bool is_Siamese(std::string featurename);
void set_appfeature(QJsonObject parms);
int VP2nbin();
#define VP1NBINS 10

int parseJson_gt(std::string jsonfile, std::string imagefolder, std::vector<TPosition>& tps, std::string& image_path);
void track_motion_compensate(cv::Mat fr_motparams, unsigned char model_reset, cv::Mat& current_motparams, std::vector<TTrack>& tk_vec);
void read_sequence_from_json(QJsonObject qo, SequenceInfo& seqinf);
void read_sequences_from_json(QJsonObject root, QString qkey, std::vector<SequenceInfo>& seqinfs);
std::shared_ptr<SequenceInfo> read_vidsnap_from_json(QJsonObject qo, std::vector<VideoSnapInfo>& vs);
void parse_train_sequence(SequenceInfo& seqInf);
void parse_train_sequences(std::vector<SequenceInfo>& sequences);
float minvisibility();

void homography(double xc, double yc, cv::Mat H, double& xx, double& yy);
bool load_cammotion(cv::Mat& hmg, unsigned char& model_reset, QJsonObject& ftjson);
void save_cammotion(cv::Mat hmg, unsigned char model_reset, QJsonObject& ftjson);
void save_object_feature(TPosition p, QJsonObject& ftjson);
bool load_object_feature(TPosition& p, QJsonObject& ftjson);
void compute_object_appfeature(cv::Mat& im,  TPosition& p, std::string feature_type);
void compute_object_appfeature_batch(cv::Mat im, std::vector<TPosition>& tps, std::string feature_type);
void compute_object_appfeature_batch(cv::Mat im, std::vector<TPosition>& tps);
bool has_appearance_data(TPosition p);

#endif // AD_UTILS_H