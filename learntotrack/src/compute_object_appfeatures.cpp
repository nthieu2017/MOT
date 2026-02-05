#include "ad_utils.h"
#include "siamesesim.h"
#include <QJsonArray>

extern int SiameseImwidth, SiameseImheight;

void save_object_feature(TPosition p, QJsonObject& ftjson)
{
    QString fieldname = "box" + QString::number(p.trackID());

    QJsonObject q;
    if(!ftjson[fieldname].isNull())
    {
        q = ftjson[fieldname].toObject();
    }

    if(appFeatureType() == HIST_STR || appFeatureType() == HISTVP1_STR 
       || appFeatureType() == AVRGB_STR || appFeatureType() == AVrgb_STR
       || appFeatureType() == MedRGB_STR || appFeatureType() == Medrgb_STR)
    {
        QJsonArray ft;
        if(has_appearance_data(p))
        {
            VisFeaturePtr papr = p.features()[appFeatureType()];

            for(int i=0; i<papr->dfeatures.size();i++)
            {
                ft.push_back(papr->dfeatures[i]);
            }
        }
        q[QString::fromStdString(appFeatureType())] = ft;
        ftjson[fieldname] = q;
    }
    else if(is_Siamese(appFeatureType()))
    {
        QJsonArray ft;

        std::shared_ptr<SiameseFeature> pf = std::static_pointer_cast<SiameseFeature>(p.features()[appFeatureType()]);

        if(!pf->sf.empty())
        {
            for(int i=0; i< pf->sf[0].size(); i++)
            {
                ft.push_back(pf->sf[0][i]);
            }
        }

        q[QString::fromStdString(appFeatureType())] = ft;
        ftjson[fieldname] = q;
    }
}

bool load_object_feature(TPosition& p, QJsonObject& ftjson)
{
    QString fieldname = "box" + QString::number(p.trackID());
    if(ftjson.find(fieldname)!= ftjson.end())
    {
        QJsonObject q = ftjson[fieldname].toObject();

        if(q.find(QString::fromStdString(appFeatureType())) != q.end())
        {
            QJsonArray ft = q[QString::fromStdString(appFeatureType())].toArray();

            if(appFeatureType() == HIST_STR || appFeatureType() == HISTVP1_STR 
               || appFeatureType() == AVRGB_STR || appFeatureType() == AVrgb_STR
               || appFeatureType() == MedRGB_STR || appFeatureType() == Medrgb_STR)
            {
                VisFeaturePtr papr(new VisFeature);
                papr->name = appFeatureType();

                for(int i=0; i< ft.size(); i++)
                {
                    papr->dfeatures.push_back(ft.at(i).toDouble());
                }

                if(!papr->dfeatures.empty())
                {
                    p.features()[appFeatureType()] = papr;
                }
            }
            else if(is_Siamese(appFeatureType()))
            {
                std::shared_ptr<SiameseFeature> papr(new SiameseFeature);
                papr->name = appFeatureType();

                std::vector<float> ff;

                for(int i=0; i< ft.size(); i++)
                {
                    ff.push_back(ft.at(i).toDouble());
                }

                if(ff.size()>0)
                {
                    papr->sf.push_back(ff);
                }

                p.features()[appFeatureType()] = papr;
            }

            return true;
        }
    }

    return false;
}

bool load_cammotion(cv::Mat& hmg, unsigned char& model_reset, QJsonObject& ftjson)
{
    QString fieldname = "homography";
    if(ftjson.find(fieldname)!= ftjson.end())
    {
        hmg = cv::Mat(3,3,CV_64F);
        QJsonArray ft = ftjson[fieldname].toArray();
        int k=0;
        for(int i=0; i < hmg.rows; i++)
        {
            for(int j=0; j< hmg.cols; j++)
            {
                hmg.at<double>(i,j) = ft.at(k++).toDouble();
            }
        }

        model_reset = ftjson["model_reset"].toInt();

        return true;
    }
    return  false;
}

void save_cammotion(cv::Mat hmg, unsigned char model_reset, QJsonObject& ftjson)
{
    QString fieldname = "homography";

    QJsonArray ft;

    for(int i=0; i < hmg.rows; i++)
    {
        for(int j=0; j< hmg.cols; j++)
        {
            ft.push_back(hmg.at<double>(i,j));
        }
    }

    ftjson[fieldname] = ft;
    ftjson["model_reset"] = model_reset;
}

static void get_color_features(const cv::Mat& im, int _x1, int _y1, int _x2, int _y2, int nbin, std::vector<double>& ft)
{
    std::vector<float> phist0(nbin),phist1(nbin),phist2(nbin);

    for(int h=0; h<nbin; h++)
    {
        phist0[h] = phist1[h] = phist2[h] = 0;
    }

    int y1 = _y1;
    if(y1<0) y1 = 0;
    int y2 = _y2;
    if(y2 >= im.rows) y2 = im.rows -1;
    int x1 = _x1;
    if(x1<0) x1 = 0;
    int x2 = _x2;
    if(x2 >= im.cols) x2 = im.cols - 1;

    for(int y = y1; y<= y2; y++)
        for(int x = x1; x<= x2; x++)
        {
            cv::Vec3b imv = im.at<cv::Vec3b>(y,x);
            //histograms
            int h;
            h = imv[0]*nbin/255;
            if(h>=nbin) h = nbin - 1;
            phist0[h]++;

            h = imv[1]*nbin/255;
            if(h>=nbin) h = nbin - 1;
            phist1[h]++;

            h = imv[2]*nbin/255;
            if(h>=nbin) h = nbin - 1;
            phist2[h]++;
        }

    int n = (y2 - y1 +1)*(x2 - x1 +1);
    if(n>0)
    {
        ft.resize(3*nbin);
        for(int h=0; h<nbin; h++)
        {
            phist0[h] /= n;
            phist1[h] /= n;
            phist2[h] /= n;

            ft[3*h] = phist0[h];
            ft[3*h + 1] = phist1[h];
            ft[3*h  + 2] = phist2[h];
        }
    }
    else
    {
        ft.clear();
        std::cout <<"found n=0\n";
    }
}

static void cropimbox(cv::Mat im, TPosition p, VisFeaturePtr ff, int imsize, std::vector<float> vmeans, std::vector<float> vstds)
{
    int w = 10;
    int y1 = p.ymin() - w;
    int y2 = p.ymax() + w;
    int x1  = p.xmin() - w;
    int x2 = p.xmax() + w;

    cv::Mat imcrop(y2 - y1 + 1, x2 - x1 + 1, CV_8UC3);

    for(int y = y1; y<= y2; y++)
        for(int x = x1; x<= x2; x++)
        {
            if(y>=0 && x>=0 & y<im.rows && x<im.cols)
            {
                imcrop.at<cv::Vec3b>(y-y1, x-x1) = im.at<cv::Vec3b>(y,x);
            }
            else
            {
                imcrop.at<cv::Vec3b>(y-y1, x-x1) = cv::Vec3b({128, 128, 128});
            }
        }

    cv::resize(imcrop, imcrop, cv::Size(imsize,imsize));

    ff->ffeatures.resize(3*imcrop.rows*imcrop.cols);
    for(int y=0; y < imcrop.rows; y++)
    {
        for(int x=0; x < imcrop.cols; x++)
        {
            cv::Vec3b imv = imcrop.at<cv::Vec3b>(y,x);
            ff->ffeatures[imcrop.cols*y + x] = (imv[2] - vmeans[2])/vstds[2];                                //R
            ff->ffeatures[imcrop.rows*imcrop.cols + (imcrop.cols*y + x)] = (imv[1] - vmeans[1])/vstds[1];    //G
            ff->ffeatures[2*imcrop.rows*imcrop.cols + (imcrop.cols*y + x)] = (imv[0] - vmeans[0])/vstds[0];  //B
        }
    }    
}

void compute_object_appfeature(cv::Mat& im,  TPosition& p, std::string feature_type)
{
    if(feature_type == HIST_STR)
    {
        VisFeaturePtr papr(new VisFeature);
        papr->name = feature_type;

        get_color_features(im, p.xmin(), p.ymin(), p.xmax(), p.ymax(), VP2nbin() , papr->dfeatures);

        if(!papr->dfeatures.empty())
        {
            p.features()[feature_type] = papr;
        }
    }
    else if(feature_type == HISTVP1_STR)
    {
        VisFeaturePtr papr(new VisFeature);
        papr->name = feature_type;

        get_color_features(im, p.xmin(), p.ymin(), p.xmax(), p.ymax(), VP1NBINS , papr->dfeatures);

        if(!papr->dfeatures.empty())
        {
            p.features()[feature_type] = papr;
        }                
    }
    else if(feature_type == MedRGB_STR || feature_type == Medrgb_STR)
    {
        VisFeaturePtr papr(new VisFeature);
        papr->name = feature_type;
        
        std::vector<double> ft;

        get_color_features(im, p.xmin(), p.ymin(), p.xmax(), p.ymax(), VP1NBINS , ft);

        if(!ft.empty())
        {
            int h0 =0, h1=0, h2 =0;
            for(int h=0; h<VP1NBINS; h++)
            {
                if(ft[3*h] > ft[3*h0])
                {
                    h0 = h;
                }
                if(ft[3*h + 1] > ft[3*h1 + 1])
                {
                    h1 = h;
                }
                if(ft[3*h + 2] > ft[3*h2 + 2])
                {
                    h2 = h;
                }
            }
            
            papr->dfeatures.resize(3);
            
            double m0 = h0/(double)VP1NBINS;
            double m1 = h1/(double)VP1NBINS;
            double m2 = h2/(double)VP1NBINS;
            
            if(feature_type == Medrgb_STR)            
            {
                double maxs = m0 > m1 ? m0 : m1;
                if(maxs < m2) maxs = m2;
                maxs += 0.001;
                m0 /= maxs;
                m1 /= maxs;
                m2 /= maxs;                
            }
            
            papr->dfeatures[0] = m0;
            papr->dfeatures[1] = m1;
            papr->dfeatures[2] = m2;
            
            p.features()[feature_type] = papr;
        }                
    }
    else if(feature_type == RAWIM64_STR)
    {
        VisFeaturePtr ff(new VisFeature);
        ff->name = RAWIM64_STR;

        cropimbox(im, p, ff, 64, {128.,128.,128.}, {255,255,255});

        p.features()[RAWIM64_STR] = ff;
    }
    else if(feature_type == Online_RAW224x224_STR)
    {
        VisFeaturePtr ff(new VisFeature);
        ff->name = Online_RAW224x224_STR;

        cropimbox(im, p, ff, 224, {0.,0.,0.}, {1.,1.,1.});

        p.features()[Online_RAW224x224_STR] = ff;
    }
    else if(feature_type == AVINT_STR)
    {
        VisFeaturePtr bf(new VisFeature);
        bf->name = AVINT_STR;

        int n = 0;

        int xmin = p.xmin();
        int ymin = p.ymin();
        int xmax = p.xmax();
        int ymax = p.ymax();
        if(xmin<0) xmin = 0;
        if(xmax>=im.cols) xmax = im.cols -1;
        if(ymin<0) ymin =0;
        if(ymax>=im.rows) ymax = im.rows -1;
        
        double s = 0;
        for(int y = ymin; y<= ymax; y++)
            for(int x = xmin; x<= xmax; x++)
            {
                cv::Vec3b v = im.at<cv::Vec3b>(y,x);
                s += (v[0] + v[1] + v[2])/3;
                n++;
            }
        bf->dfeatures.resize(1);
        bf->dfeatures[0] = n > 0 ? 0.01*s/n : 1.28;
        p.features()[AVINT_STR] = bf;
    }
    else if(feature_type == AVRGB_STR || feature_type == AVrgb_STR)
    {
        VisFeaturePtr bf(new VisFeature);
        bf->name = feature_type;

        int n = 0;
        
        int xmin = p.xmin();
        int ymin = p.ymin();
        int xmax = p.xmax();
        int ymax = p.ymax();
        if(xmin<0) xmin = 0;
        if(xmax>=im.cols) xmax = im.cols -1;
        if(ymin<0) ymin =0;
        if(ymax>=im.rows) ymax = im.rows -1;

        double s0 = 0, s1 = 0, s2 = 0;
        for(int y = ymin; y<= ymax; y++)
            for(int x = xmin; x<= xmax; x++)
            {
                cv::Vec3b v = im.at<cv::Vec3b>(y,x);
                s0 += v[0];
                s1 += v[1];
                s2 += v[2];
                n++;
            }
        bf->dfeatures.resize(3);
        if(n>0)
        {
            s0 /= n;
            s1 /= n;
            s2 /= n;
        }
        else
        {
            s0 = s1 = s2 = 128;
        }             
        
        if(feature_type == AVRGB_STR)
        {
            bf->dfeatures[0] = 0.01*s0;
            bf->dfeatures[1] = 0.01*s1;
            bf->dfeatures[2] = 0.01*s2;
        }
        else
        {
            double maxs = s0 > s1 ? s0 : s1;
            if(maxs < s2) maxs = s2;
            maxs += 0.1;
            s0 /= maxs;
            s1 /= maxs;
            s2 /= maxs;

            bf->dfeatures[0] = 2.55*s0;
            bf->dfeatures[1] = 2.55*s1;
            bf->dfeatures[2] = 2.55*s2;
        }
        
        p.features()[feature_type] = bf;
    }    
    else if (is_Siamese(feature_type))
    {
        std::cout << "Siamese for individual objects not implemented yet\n";
        exit(0);
    }
}

void compute_object_appfeature(cv::Mat& im,  TPosition& p)
{
    compute_object_appfeature(im,  p, appFeatureType());
}

void compute_object_appfeature_batch(cv::Mat im, std::vector<TPosition>& tps, std::string feature_type)
{
    if(is_Siamese(feature_type))
    {
        compute_siamese_features_for_impatches(im, tps);    
    }
    else
    {
        for(auto & p : tps)
        {
            compute_object_appfeature(im,  p);
        }
    }
}

void compute_object_appfeature_batch(cv::Mat im, std::vector<TPosition>& tps)
{
    compute_object_appfeature_batch(im, tps, appFeatureType());
}

void add_hist2track(TTrack &tck, TPosition pp)
{
    if(tck.target_features().find(HIST_STR)== tck.target_features().end())
    {
        if(pp.features().find(HIST_STR) != pp.features().end())
        {
            VisFeaturePtr sf = pp.features()[HIST_STR]->clone();
            sf->ifeatures.resize(1);
            sf->ifeatures[0] = 1;   //counter
            tck.target_features()[HIST_STR] = sf;
        }
    }
    else
    {
        VisFeaturePtr sf = tck.target_features()[HIST_STR];
        int cnt = sf->ifeatures[0];
        if(pp.features().find(HIST_STR) != pp.features().end())
        {
            VisFeaturePtr af = pp.features()[HIST_STR];
            for(int i=0; i< af->dfeatures.size(); i++ )
            {
                sf->dfeatures[i] = (cnt*sf->dfeatures[i] + af->dfeatures[i])/(cnt+1);
            }
            sf->ifeatures[0] = cnt +1;
        }
    }
}

void add_histvp12track(TTrack &tck, TPosition pp)
{
    if(pp.features().find(HISTVP1_STR) != pp.features().end())
    {
        VisFeaturePtr bf = pp.features()[HISTVP1_STR];

        if(tck.length()>1)
        {
            VisFeaturePtr tf = tck.target_features()[HISTVP1_STR];
            //update histograms
            double w2 = 1.0/tck.length();
            double w1 = 1 - w2;
            for(int i=0; i<VP1NBINS; i++)
            {
                tf->dfeatures[3*i] = w1*tf->dfeatures[3*i] + w2*bf->dfeatures[3*i];
                tf->dfeatures[3*i+1] = w1*tf->dfeatures[3*i+1] + w2*bf->dfeatures[3*i+1];
                tf->dfeatures[3*i+2] = w1*tf->dfeatures[3*i+2] + w2*bf->dfeatures[3*i+2];
            }
        }
        else
        {
            VisFeaturePtr tf(new VisFeature);
            tf->name = HISTVP1_STR;

            tf->dfeatures = bf->dfeatures;      //copy histograms

            tck.target_features()[HISTVP1_STR] = tf;
        }
    }
}

void add_app2track(TTrack &tck, TPosition pp, std::string modelstr)
{
    if(modelstr==HIST_STR)
    {
        add_hist2track(tck, pp);
    }
    else if(modelstr==HISTVP1_STR)
    {
        add_histvp12track(tck, pp);
    }
    else if(is_Siamese(modelstr))
    {
       //add_siamese2track(tck, pp);
    }
}

void TTrack::addposition(TPosition pp)
{
    dt->tp.push_back(pp);

    add_app2track(*this, pp, appFeatureType());
}