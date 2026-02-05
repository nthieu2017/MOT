#ifndef TTRACK_H
#define TTRACK_H

#include <list>
#include <vector>
#include <memory>
#include <map>
#include "opencv2/opencv.hpp"


struct VisFeature;

typedef std::shared_ptr<VisFeature> VisFeaturePtr;

struct VisFeature
{
    std::string name;                                   //feature name
    std::vector<double> dfeatures;                      //double/float features
    std::vector<float> ffeatures;
    std::vector<int> ifeatures;                         //int features
    std::vector<uchar> bfeatures; 

    virtual VisFeaturePtr clone() const
    {
        VisFeaturePtr bp(new VisFeature);
        *bp = *this;

        return  bp;
    }
};

struct Box
{
    Box() {}
    Box(float x1, float y1, float x2, float y2) :
        xmin(x1), ymin(y1), xmax(x2), ymax(y2) {}
    float xmin, xmax, ymin, ymax;

    float IoU(const Box &b) const;
    float dx() const { return xmax -xmin; }
    float dy() const { return ymax -ymin; }

    friend std::ostream & operator << (std::ostream &out, const Box &b);
};

class TPosition
{
public:
    struct PositionData
    {
        PositionData()
        {
            occ = 0;
            trackID = -1;
            class_lab = -1;
        }

        Box bd;                                         //bounding box
        Box org_bd;                                     //original bounding boxes before homographic warpping
        int id;                                         //box id

        int class_lab;                                  //class label  (when classification is available)
        std::map<int,double> class_prob;                //class probabilties

        std::map<std::string,VisFeaturePtr> features;      //features extracted by detector (if available)
        double time;                        //time stamp im msec
        unsigned char occ;                  //occlusion flag
        std::string imfile;

        int trackID;
        float visibility;

        int refCount;
    };


    TPosition();
    ~TPosition();
    TPosition(const TPosition &other);
    TPosition& operator=( const TPosition& other );

    PositionData *dt;

    Box&   bd() const { return dt->bd; }    //note: after homographing warping xmin,ymin, xmax, ymax do not represent a bounding box, rarher just the transformation of two corner points (xmin,ymin) and (xmax, ymax)
    float& xmin() const { return dt->bd.xmin;}
    float& ymin() const { return dt->bd.ymin;}
    float& xmax() const { return dt->bd.xmax;}
    float& ymax() const { return dt->bd.ymax;}

    Box& org_bd() const { return dt->org_bd; }

    int& class_lab() const { return dt->class_lab; }

    double& time() const { return dt->time;}
    unsigned char& occ() const { return dt->occ;}
    std::string& imfile() const { return dt->imfile;}
    int& trackID() const { return dt->trackID; }
    float& visibility() const { return dt->visibility; }
    int& id() const { return dt->id; }

    std::map<std::string,VisFeaturePtr>& features() const { return dt->features; }

    TPosition clone();

};

struct TTrackData
{
    int ID=-1;                                         //track ID
    std::list<TPosition> tp;			//sequence of detected positions

    std::map<std::string, VisFeaturePtr> target_features;

    int suspendframes=0;

    int refCount;
};


class TTrack
{
public:
    TTrack()
    {
        dt = new TTrackData();
        dt->refCount = 1;
    }
    ~TTrack()
    {
        if ( --dt->refCount == 0 ) delete dt;
    }

    TTrack(const TTrack& other)
    {
        dt = other.dt;
        dt->refCount++;
    }

    TTrack& operator=(const TTrack& other)
        {
            if(this!=&other)
            {
                if ( --dt->refCount == 0 ) delete dt;
                dt = other.dt;
                other.dt->refCount++;
            }
            return *this;
        }

    TTrackData *dt;

    typedef std::list<TPosition>::iterator PositionItr;
    typedef std::list<TPosition>::reverse_iterator ReversePositionItr;

    TTrack clone();

    PositionItr begin() const { return dt->tp.begin(); }
    PositionItr end() const { return dt->tp.end(); }
    ReversePositionItr rbegin() const { return dt->tp.rbegin(); }
    ReversePositionItr rend() const { return dt->tp.rend(); }
    TPosition first_pos() const { return dt->tp.front(); }
    TPosition last_pos() const { return  dt->tp.back(); }

    double start_time() const { return first_pos().time(); }
    double end_time() const { return last_pos().time(); }

    std::map<std::string, VisFeaturePtr>& target_features() { return dt->target_features; }

    int length() const { return dt->tp.size();}
    bool empty() const { return dt->tp.empty();}
    int ID() const { return dt->ID;}

    void addposition(TPosition pp);

    void warp2d(cv::Mat relTrans);

    void suspend() { dt->suspendframes++; }
    void clear_suspend() { dt->suspendframes = 0; }
    unsigned char is_suspended() const {	return dt->suspendframes>0 ? 1 : 0;}
    int suspendedframes() const { return dt->suspendframes; }
};

typedef std::shared_ptr<TTrack> TTrackPtr;

int compute_groundtruth_track_id(TTrack tk);
int compute_groundtruth_track_id_begin(TTrack tk);

#endif // TTRACK_H
