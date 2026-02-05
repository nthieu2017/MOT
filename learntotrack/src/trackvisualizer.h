#ifndef TRACKVISUALIZER_H
#define TRACKVISUALIZER_H

#include "ttrack.h"

class TrackVisualizer
{
public:
    TrackVisualizer();

    int linethick;
    int rectthick;
    float _fontscl;
    double max_displayed_duration;           //in sec
    bool tick = false;
    int colorcnt = 8;

    //draw a track on given image
    void drawtrack(TTrack& t, cv::Mat& im, bool showtrajectory=true, bool showframe=true, float ofs_x=0, float ofs_y=0);

};

void getcolorcode(int id, int &R, int &G, int &B);
void getcolorcode64(int id, int &R, int &G, int &B);
void visualize_trackscene(cv::Mat& im, std::vector<TTrack>& active_tracks, std::vector<TPosition>& objs, double time);
void visualize_trackscene(cv::Mat& im, std::vector<TTrack>& active_tracks, std::vector<TTrack>& susp_tracks, double time);

#endif // TRACKVISUALIZER_H