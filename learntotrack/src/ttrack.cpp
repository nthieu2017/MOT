#include "ttrack.h"
#include <iostream>

float IoUf(float xa1, float ya1, float xa2, float ya2, float xb1, float yb1, float xb2, float yb2)
{
    if(xa2 <= xb1 || xb2 <= xa1 || ya2 <= yb1 || yb2 <= ya1 ) return 0;

    float x1 = xa1 > xb1 ? xa1 :  xb1;
    float x2 = xa2 < xb2 ? xa2 :  xb2;
    float y1 = ya1 > yb1 ? ya1 :  yb1;
    float y2 = ya2 < yb2 ? ya2 :  yb2;

    float overlapArea = (x2 - x1)*(y2 - y1);

    float boxaArea = (xa2 - xa1)*(ya2 - ya1);
    float boxbArea = (xb2 - xb1)*(yb2 - yb1);

    float unionArea = boxaArea + boxbArea - overlapArea;

    return  overlapArea/unionArea;
}

std::ostream & operator << (std::ostream &out, const Box &b)
{
    out << "[" << b.xmin << "," << b.ymin << "," << b.xmax << "," << b.ymax << "]";
    return out;
}

float Box::IoU(const Box &b) const
{
    return IoUf(xmin, ymin, xmax, ymax, b.xmin, b.ymin, b.xmax, b.ymax);
}

TPosition::TPosition()
{
    dt = new PositionData();

    dt->refCount = 1;
}


TPosition::TPosition(const TPosition &other)
{
    dt = other.dt;
    dt->refCount++;
}

TPosition& TPosition::operator=( const TPosition& other )
{
    if (this == &other) {
        return *this;
    }

    other.dt->refCount++;
    if ( --dt->refCount == 0 )
            delete dt;
    dt = other.dt;
    return *this;
}

TPosition::~TPosition()
{
    if ( --dt->refCount == 0 )delete dt;
}

TPosition TPosition::clone()
{
    TPosition p;
    p.bd() = dt->bd;
    p.org_bd() = dt->org_bd;
    p.class_lab() = dt->class_lab;
    p.features() = dt->features;
    p.time() = dt->time;
    p.imfile() = dt->imfile;
    p.trackID() = dt->trackID;
    p.dt->id = dt->id;

    return p;
}

void homography(double xc, double yc, cv::Mat H, double& xx, double& yy)
{
    xx = H.at<double>(0,0)*xc + H.at<double>(0,1)*yc + H.at<double>(0,2);
    yy = H.at<double>(1,0)*xc + H.at<double>(1,1)*yc + H.at<double>(1,2);
    double zz = H.at<double>(2,0)*xc + H.at<double>(2,1)*yc + H.at<double>(2,2);
    if(fabs(zz)>1e-10)
    {
        xx /= zz;
        yy /=zz;
    }
    else if(zz>0)
    {
        xx *= 1e10;
        yy *= 1e10;
    }
    else
    {
        xx *= -1e10;
        yy *= -1e10;
    }
}

void TTrack:: warp2d(cv::Mat relTrans)
{
    double Ox, Oy;
    homography(0, 0, relTrans, Ox, Oy);

    //warp every position in the trajectory to a new frame
    for(auto & p : dt->tp)
    {
        double xx , yy;
        homography(p.xmin(), p.ymin(), relTrans, xx, yy);
        p.xmin() = xx;
        p.ymin() = yy;

        homography(p.xmax(), p.ymax(), relTrans, xx, yy);
        p.xmax() = xx;
        p.ymax() = yy;
    }
}


int compute_groundtruth_track_id(TTrack tk)
{
    //determine the groundtruth track id
    std::map<int,int> idcnt;
    int ntk = 0;
    TTrack::ReversePositionItr rpt = tk.rbegin();
    for(int i=0; i<20 && rpt != tk.rend(); i++, rpt++)
    {
        if(rpt->occ()) continue;

        //count the occurences of each groundtruth id over the past 20m frames
        int tkid = rpt->trackID();
        if(tkid >=0)
        {
            if(idcnt.find(tkid)== idcnt.end())
            {
                idcnt[tkid] = 1;
            }
            else
            {
                idcnt[tkid]++;
            }
        }
        ntk++;
    }

    int gtid = -1;
    for(auto & p: idcnt)
    {
        //select the id that occurred more than half of the times
        if(p.second>0.5*ntk)
        {
            gtid = p.first;
        }
    }

    return gtid;
}

int compute_groundtruth_track_id_begin(TTrack tk)
{
    //determine the groundtruth track id
    std::map<int,int> idcnt;
    int ntk = 0;
    TTrack::PositionItr rpt = tk.begin();
    for(int i=0; i<20 && rpt != tk.end(); i++, rpt++)
    {
        if(rpt->occ()) continue;

        //count the occurences of each groundtruth id over the past 20m frames
        int tkid = rpt->trackID();
        if(tkid >=0)
        {
            if(idcnt.find(tkid)== idcnt.end())
            {
                idcnt[tkid] = 1;
            }
            else
            {
                idcnt[tkid]++;
            }
        }
        ntk++;
    }

    int gtid = -1;
    for(auto & p: idcnt)
    {
        //select the id that occurred more than half of the times
        if(p.second>0.5*ntk)
        {
            gtid = p.first;
        }
    }

    return gtid;
}


TTrack TTrack::clone()
{
    TTrack t;

    t.dt->ID = ID();

    for(auto & p: dt->tp)
    {
        t.dt->tp.push_back(p);
    }

    for(auto &f : target_features())
    {
        t.dt->target_features[f.first] = f.second->clone();
    }

    return t;
}
