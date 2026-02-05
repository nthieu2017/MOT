#ifndef MTPerfEval_H
#define MTPerfEval_H

#include <string>

struct MtPerfEvalOption
{
    bool showidstat = false;
    bool showoccstat = false;
    bool showdetail = false;
    bool showmaf = false;
    bool showgt = false;
    bool showres = false;
    bool skipobjerr = false;  
    
    double iouthr = 0.4;
    int start_f = 0;
    int end_f = -1;
    
    std::string vis = "-1";
    
    bool dgtOption = false;                 //use only groundtruth that are matched with the results
    bool gtvisthrOption = false;            //use only groundtruth with high enough visibility
    double gtvisibthr = 0.6;
};

struct MtPerfEvalRes
{
    size_t gtcount = 0;                     //count of groundtruth objects
    size_t ndetects = 0;                    //count of detected objects
    
    size_t nsuccess_obj = 0;
    
    size_t noccrecovered = 0;
    size_t nocclusions = 0;
        
    size_t ngttracks = 0;                   //count of groundtruth tracks
    size_t success_tracks = 0;
    
    size_t n_res2gtpairs = 0;               //count of possible result_to_gt pairs
    double gt_impurity = 0;
    double res_impurity = 0;
    
    size_t nidchanges = 0;
    size_t nidsw = 0;
    
    double success_track_rate() const
    {
        return success_tracks / (double) ngttracks;
    }
    
    void print();
    MtPerfEvalRes& operator+=(const MtPerfEvalRes& rhs);
};

int perEval_onevid(std::string groundtruthJSONfolder, std::string resJSONfolder, std::string imdir, 
                   MtPerfEvalOption evalopts, MtPerfEvalRes &res);

#endif MTPerfEval_H