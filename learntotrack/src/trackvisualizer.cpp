#include "trackvisualizer.h"

void getcolorcode(int id, int &R, int &G, int &B)
{
    //1=Red; 2=Green; 3=Yellow; 4: Blue
    if((id&7)==0)
    {
        B = R = 128; G = 255;
    }
    else
    {
                            if((id & 4) >0)
                            {
                                B = 255;
                            }
                            else
                            {
                                B = 0;
                            }

                            if((id & 2) >0)
                            {
                                G = 255;
                            }
                            else
                            {
                                G = 0;
                            }

                            if((id & 1) >0)
                            {
                                R = 255;
                            }
                            else
                            {
                                R = 0;
                            }
    }
}

void getcolorcode64(int _id, int &R, int &G, int &B)
{
    int id = (_id*7) % 64;
    //1=Red; 2=Green; 3=Yellow; 4: Blue
    if((id & 63)==0)
    {
        B = R = 128; G = 255;
    }
    else
    {
        R = (id & 3)*85;
        G = ((id>>2) & 3)*85;
        B = ((id>>4) & 3)*85;
    }
}

TrackVisualizer::TrackVisualizer()
{
    rectthick = 2;
    _fontscl = 1;
    linethick = 1;
    max_displayed_duration = 1000;
}

void TrackVisualizer::drawtrack(TTrack& tr, cv::Mat& outim, bool showtrajectory, bool showframe, float ofs_x, float ofs_y)
{
    int R,G,B;
    if(colorcnt== 64)
    {
        getcolorcode64(tr.ID(), R, G, B);
    }
    else
    {
        getcolorcode(tr.ID(), R, G, B);
    }

    //draw trajectory
    if(showtrajectory)
    {
        std::list<TPosition>::iterator f;
        f = tr.dt->tp.begin();

        int xold, yold;

        for(int n = 0; f!=tr.dt->tp.end(); f++)
        {
            if(f->time() > tr.end_time() - max_displayed_duration*1000)
            {
                int xnew = ofs_x + (f->bd().xmin + f->bd().xmax)/2;
                int ynew = ofs_y + (f->bd().ymin + f->bd().ymax)/2;

                if(n>0)
                {
                    if(!f->occ())
                    {
                        cv::line(outim,cv::Point(xold, yold), cv::Point(xnew, ynew), cv::Scalar(R,G,B), linethick);
                    }
                    else
                        cv::line(outim,cv::Point(xold, yold), cv::Point((xold + xnew)/2, (yold+ynew)/2), cv::Scalar(R,G,B), linethick);
                    if(tick) cv::circle(outim, cv::Point(xnew, ynew), 2, cv::Scalar(R,G,B));
                }

                xold = xnew;
                yold = ynew;
                n++;

            }
        }
    }

    if(showframe)
    {
        //draw frame and ID
        TPosition pos = tr.last_pos();
        std::stringstream ss;
        ss << (tr.ID()%100);
        //ss << ", " <<std::setprecision( 1 ) <<  (int) (4*tr.dt->vx*tr.dt->vx) <<"mph";
        double fontScale = 0.0015*outim.rows*_fontscl;

        cv::rectangle(outim, cv::Point(ofs_x + pos.xmin(),ofs_y + pos.ymin()), cv::Point(ofs_x +pos.xmax(), ofs_y + pos.ymax()), cv::Scalar(R,G,B),rectthick);
        cv::putText(outim,ss.str(),cv::Point(ofs_x +pos.xmin(), ofs_y + pos.ymin()-8),cv::FONT_HERSHEY_PLAIN,fontScale,cv::Scalar(R,G,B),rectthick);
    }
}

void visualize_trackscene(cv::Mat& im, std::vector<TTrack>& active_tracks, std::vector<TTrack>& susp_tracks, double time)
{
    if(time>0)
    {
        std::stringstream tmstr;
        tmstr << (long long int) time;
        cv::putText(im, tmstr.str(), cv::Point(20, 40), 6, 1, cv::Scalar(0, 255, 255), 2);
    }

    TrackVisualizer vis;
    vis._fontscl = 2;

    for(auto& t : active_tracks)
    {
        vis.drawtrack(t, im);
    }

    for(auto& t : susp_tracks)
    {
        vis.drawtrack(t, im);
    }
}

void visualize_trackscene(cv::Mat& im, std::vector<TTrack>& active_tracks, std::vector<TPosition>& objs, double time)
{
    if(time>0)
    {
        std::stringstream tmstr;
        tmstr << (long long int) time;
        cv::putText(im, tmstr.str(), cv::Point(20, 40), 6, 1, cv::Scalar(0, 255, 255), 2);
    }

    TrackVisualizer vis;
    vis._fontscl = 2;

    for(auto& t : active_tracks)
    {
        vis.drawtrack(t, im);
    }

    for(auto& p: objs)
    {
        int R,G,B;
        getcolorcode(p.trackID(), R, G, B);

        cv::rectangle(im, cv::Point(p.xmin(),p.ymin()), cv::Point(p.xmax(),p.ymax()), cv::Scalar(R,G,B),vis.rectthick);
    }
}
