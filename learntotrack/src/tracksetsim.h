#ifndef TRACKSETSIM_H
#define TRACKSETSIM_H

#include <torch/torch.h>
#include "ad_utils.h"
#include "ttrack.h"

struct TrackSetSimulParams
{
    float vxmax = 15, vymax = 15;          //relative to a 400x400 image
    //float vxmax = 1, vymax = 1;
    //float sx = 2, sy = 2;
    float sx = 0.2, sy = 0.2;
    float wmax = 100, wmin = 15;
    float vwmax = 1;
    float sw = 0.05;

    float p_static = 0;                    //prob static objects
    
    float p_nonlinear = 0;                 //prob of non-linear motion (with acceleraion)
    double axmax = 0.1, aymax = 0.1;       //max acceleration 
    double curvt_max = 0.01;               //max curvature

    int app_duplicate = 0;
    float p_difficult = 0;
    
    float p_use_sensor = 0.33;
    float p_ground_vehicle = 0.5;
    float sensor_elevation_max = 10;
    float sensor_elevation_min = -90;
    float sensor_roll_max = 5;
    float FOV_min = 15, FOV_max = 75;
    float alt2focal = 100;
};

struct TrackSetSamplingParams
{
    bool flipboxes = false;
    bool shiftboxes = false;
    bool timereverse = false;
    
    float dx = 0, dy = 0;    
};


struct TrackSetOptions
{
    float simul = 0;
    int use_motion = 1;
    int use_appearance = 0;
    bool use_size = true;              //using size (valid only when use_appearance=1)
    
    double timestep = 10;
    double normimsize = 400.0;         //normalized image size (400x400)

    int maxntracks = 5;//10;
    int max_track_length = 100;//100;
    int max_data_length = 500;       //max data sequence length = maxntracks * max_track_length
                                      //if <=0, no limit is set
    int mintracklength = 4;
    
    bool shuffle = true;                //randomly shuffle the input sequence
    bool ignore_max_data_length = false;         //no limit on data length, 
                                                 //may still uses max_data_length for breaking the long sequence into shorter ones later on

    float p_occ = 0.1;                  //probability of occlusions
    int maxocclength = 10;

    float p_detect_fail = 0.4;          //probability of detection failure   
    
    std::string visdir;

    TrackSetSimulParams tssp;

    TrackSetSamplingParams smpl;
};

class TrackSet : public torch::data::datasets::StreamDataset<TrackSet>
{
public:
    TrackSet(std::vector<SequenceInfo>& _seqInfs, TrackSetOptions _opt);

    std::vector<torch::data::Example<>> get_batch(size_t batchsize) override;

    torch::optional<size_t> size() const override {
        //return  torch::optional<size_t>();
        //return _totalframecout;
        //return seqInfs.size();
        return 1024;
      }

    std::vector<SequenceInfo>& seqInfs;    
    size_t _totalframecout;
    TrackSetOptions opt;  
    
    std::vector<double> activeframes_count;
    std::vector<std::vector<float>> activeframes_flags;
};

#define YLABDIM 6

void simul_trackset(int nb, std::vector<std::vector<float>>& xb, std::vector<std::vector<float>>& yb, TrackSetOptions opt);
void simulapp_trackset(int nb, const std::vector<SequenceInfo> seqInfs, std::vector<std::vector<float>>& xb, std::vector<std::vector<float>>& yb, 
                       TrackSetOptions opt);
bool sample_part_of_vid(const SequenceInfo& seqInf, int frme, TrackSetOptions opt,
                        std::vector<float>& d_vec, std::vector<float>& r_lab_track, std::string& scene_note,
                       int& nmax_reached, int& nwinsize_reduction);
bool sample_part_of_vid(const SequenceInfo& seqInf, int frme, TrackSetOptions opt,
                        std::vector<float>& d_vec, std::vector<float>& r_lab_track,
                       int& nmax_reached, int& nwinsize_reduction);

void get_activeframes_count(std::vector<SequenceInfo>& seqInfs, std::vector<double>& activeframes_count, 
                            std::vector<std::vector<float>>& activeframes_flags, TrackSetOptions opt);
void sample_trackset_from_vids(int nb, std::vector<SequenceInfo>& seqInfs, 
                               const std::vector<double>& activeframes_count,
                               const std::vector<std::vector<float>>& activeframes_flags,
                               std::vector<std::vector<float>>& xb, std::vector<std::vector<float>>& yb, std::vector<std::string>& dnotes,
                               TrackSetOptions opt);
void sample_trackset_from_vids(int nb, std::vector<SequenceInfo>& seqInfs, std::vector<std::vector<float>>& xb, std::vector<std::vector<float>>& yb, TrackSetOptions opt);
void sample_trackset_from_vids(int nb, std::vector<SequenceInfo>& seqInfs, 
                               std::vector<std::vector<float>>& xb, std::vector<std::vector<float>>& yb, std::vector<std::string>& dnotes,
                               TrackSetOptions opt);

void sample_trackset_from_vids_2files(int nb, std::vector<SequenceInfo>& seqInfs, 
                               std::string outdir, std::string fnamepattern, std::vector<std::string>& binfiles, TrackSetOptions opt);
bool bin2trackset(std::string filepath, std::vector<float>& xb, std::vector<float>& yb);
bool trackset2bin(std::vector<float>& xb, std::vector<float>& yb, std::string filepath);


#endif // TRACKSETSIM_H
