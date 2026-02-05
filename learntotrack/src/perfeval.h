#ifndef perfeval_h
#define perfeval_h

#include <vector>
#include <math.h>

struct TrackingPerformanceStats
{
    int nobj = 0;                                 //total number of detections
    int id_changes = 0;                           //number of times when a groundtruth track changes its result ID
    int id_switches = 0;                          //number of times when a result track changes its groundtruth ID
    int success_objs = 0;                         //number of detections that are correctly assigned (based on Hungarian ID matching)
    
    long long int nobjpairs = 0;
    long long int false_negative_pairs = 0;
    long long int false_positive_pairs = 0;    
    long long int groundtruth_postive_pairs = 0;
    
    int nobj_lastframe = 0;                       //number of objects in the last frame (used as queries)
    long long int lastframeclass_error = 0;       //number of objects that are classified to a wrong last-frame object 
    
    int nres_tracks = 0;
    int ngt_tracks = 0;
    int success_tracks = 0;                       //number of result/groundtruth tracks that perfectly match
    
    int nocclusions = 0;
    int occlusion_recovered = 0;
    
    double res_impurity = 0;                      //impurity (fragmentation) of result tracks
    double gt_impurity = 0;                       //impurity of groundtruth tracks
    
    bool count_error_objs = true;
    bool showoccstat = false;
    bool showdetail = false;
    
    float pair_assigment_error()
    {
        return nobjpairs == 0 ? 0 : (false_negative_pairs + false_positive_pairs)/(double) nobjpairs;
    }
    
    float pair_false_negative()
    {
        return nobjpairs == 0 ? 0 : false_negative_pairs/(double) nobjpairs;
    }
    
    float pair_false_positive()
    {
        return nobjpairs == 0 ? 0 : false_positive_pairs/(double) nobjpairs;
    }
    
    float pair_recall()
    {
        return groundtruth_postive_pairs == 0 ? 0 : (groundtruth_postive_pairs - false_negative_pairs) / (double) groundtruth_postive_pairs;
    }
    
    float pair_precision()
    {
        double declared_positives = groundtruth_postive_pairs - false_negative_pairs + false_positive_pairs;
        return declared_positives==0 ? 0 : (groundtruth_postive_pairs - false_negative_pairs) / declared_positives;
    }
    
    float occlusion_fail()
    {
        return nocclusions == 0 ? 0 : 1 - occlusion_recovered/ (double) nocclusions;
    }
    
    float ID_change()
    {
        return nobj ==0 ? 0 : id_changes / (double) nobj;
    }
    
    float ID_switch()
    {
        return nobj ==0 ? 0 : id_switches / (double) nobj;
    }
    
    float error_tracks()
    {
        return ngt_tracks==0 ? 0 : 1 - success_tracks / (double) ngt_tracks;
    }
    
    float error_objs()
    {
        return nobj==0 ? 0 : 1 - success_objs / (double) nobj;
    }
    
    float r_impurity()
    {
        //represents on average the number of fragments that are broken from a result track
        //min = 1 
        //higher value means different groundtruth tracks are mapped to the same result tracks (many ID switches)
        return exp(res_impurity);
    }
    
    float g_impurity()
    {
        //represents on average the number of fragments that are broken from a groundtruth track
        //min = 1
        //higher value means different result tracks are mapped to the same groundtruth track (many ID changes)
        return exp(gt_impurity);
    }
    
    float lastframe_querry_error()
    {
        return nobj ==0 ? 0 : lastframeclass_error / (double) nobj;
    }
};

void trackset_perfeval(std::vector<float> xins, int indim, std::vector<int> mapx, std::vector<int> i2c_map, 
                       std::vector<int> labin, double timestep, TrackingPerformanceStats& trPSt);

#endif