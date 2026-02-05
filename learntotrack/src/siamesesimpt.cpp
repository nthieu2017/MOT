#include "siamese_model.h"
#include "siamesesim.h"
#include <QFileInfo>
#include <QJsonDocument>
#include <QJsonObject>
#include "dataload_context.h"

at::Tensor im2data(cv::Mat im)
{
    if(im.channels()==3)
    {
        std::vector<cv::Mat> channels(3);
        cv::split(im, channels);

        auto R = torch::from_blob(
                    channels[2].ptr(),
        {im.rows, im.cols},
        torch::kUInt8);
        auto G = torch::from_blob(
                    channels[1].ptr(),
        {im.rows, im.cols},
        torch::kUInt8);
        auto B = torch::from_blob(
                    channels[0].ptr(),
        {im.rows, im.cols},
        torch::kUInt8);

        auto tdata = torch::cat({R, G, B})
                .view({3, im.rows, im.cols})
                .to(torch::kFloat);

        return  tdata;
    }
    else
    {
        auto imdata = torch::from_blob(im.data, {im.rows, im.cols}, torch::kUInt8);
        auto tdata = imdata.clone();
        return tdata.view({1, im.rows, im.cols}).to(torch::kFloat);

    }
}

cv::Mat tensor2im(at::Tensor x)
{
    auto tdata = x.cpu().to(torch::kUInt8);
    int imheight = x.size(1);
    int imwidth = x.size(2);
    auto rd = tdata.slice(0,2,3);    
    auto gd = tdata.slice(0,1,2);
    auto bd = tdata.slice(0,0,1);
    //std::vector<uchar> rv(rd.data_ptr<uchar>(), rd.data_ptr<uchar>() + rd.numel());
    //std::vector<uchar> gv(gd.data_ptr<uchar>(), gd.data_ptr<uchar>() + gd.numel());
    //std::vector<uchar> rv(bd.data_ptr<uchar>(), bd.data_ptr<uchar>() + bd.numel());
    cv::Mat R(imheight, imwidth, CV_8UC1, rd.data_ptr<uchar>());
    cv::Mat G(imheight, imwidth, CV_8UC1, gd.data_ptr<uchar>());
    cv::Mat B(imheight, imwidth, CV_8UC1, bd.data_ptr<uchar>());
    std::vector<cv::Mat> channels = {B, G, R};
    cv::Mat merged;
    cv::merge(channels,merged);
    return merged;
}

static std::shared_ptr<SiameseNet> snet;
//static std::string modelfile = "/home/casa/Hieu/prog/siamesept/backup/VeRIRes50u_dis_140000.pt";
static std::string SMmodelname = "MOTRes50u_dis";
//static std::string modelfile = "vismetrics/MixRes50_dis/best_model.pt";
static std::map<std::string, std::string> SmModels = 
{{"MOTRes50u_dis", "vismetrics/MOTRes50u_dis_70000.pt"},
 {"MixRes50_dis", "vismetrics/MixRes50_dis/best_model.pt"},
 {"mbMixRes50_dis", "vismetrics/mbMixRes50_dis/best_model.pt"},
 {"smResNet50_256_proxy", "vismetrics/smResNet50_256_proxy/best_model.pt"},
 {"mbResNet50V2_dis", "vismetrics/mbResNet50V2_dis/best_model.pt"}};


int SiameseImwidth = 224, SiameseImheight = 224;

bool load_smnet()
{
    torch::serialize::InputArchive in_archive, sarchive;
    
    std::string modelfile = SmModels[SMmodelname];
    
    try
    {
        in_archive.load_from(modelfile);
    }
    catch(...)
    {
        std::cout << "failed to load model:" << modelfile << std::endl;
        exit(0);
    }

    in_archive.read("model", sarchive);

    torch::IValue pval;
    in_archive.read("params", pval);
    std::string paramstr = pval.toStringRef();

    QJsonDocument d = QJsonDocument::fromJson(QString::fromStdString(paramstr).toUtf8());
    QJsonObject parms = d.object();

    std::string netmodel =  parms["netmodel"].toString().toStdString();
    std::cout << "netmodel=" << netmodel << std::endl;
        
    if(netmodel == "smResNet50u")
    {        
        snet = std::shared_ptr<SiameseNet>(new smResNet50u);        
    }
    else if(netmodel == "smResNet50")
    {
        snet = std::shared_ptr<smResNet50> (new smResNet50);        
    }    
    else if(netmodel == "smResNet50_256")
    {
        snet = std::shared_ptr<smResNet50> (new smResNet50(256));        
    }  
    else if(netmodel == "smResNet50_512")
    {
        snet = std::shared_ptr<smResNet50> (new smResNet50(512));        
    }  
    else if(netmodel == "mbResNet50")
    {
        snet = std::shared_ptr<SiameseNet>(new mbResNet50);
    }
    else if(netmodel == "mbResNet50_256")
    {
        snet = std::shared_ptr<SiameseNet>(new mbResNet50(256));
    }
    else if(netmodel == "mbResNet50_512")
    {
        snet = std::shared_ptr<SiameseNet>(new mbResNet50(512));
    }
    else if(netmodel == "mbResNet50V2")
    {
        snet = std::shared_ptr<SiameseNet>(new mbResNet50V2);
    }
    else if(netmodel == "mbResNet50V2_256")
    {
        snet = std::shared_ptr<SiameseNet>(new mbResNet50V2(256));
    }
    
    snet->load(sarchive);         
    snet->to(torch::kCUDA);

    std::cout << "visual metric model loaded from " << modelfile << std::endl;
                                               

    SiameseImwidth = snet->in_width();
    SiameseImheight = snet->in_height();

    //setting the network on the test mode
    torch::NoGradGuard no_grad;
    snet->eval();
    
    return true;

}

std::shared_ptr<SiameseNet> sm_Net()
{
    return snet;
}

std::string SiameseFeatureName()
{
    return "Siamese" + SMmodelname;
}

bool SetSiameseModel(std::string SMfeaturename)
{
    std::string modelname = SMfeaturename.substr(7);
    if(SmModels.find(modelname) != SmModels.end())
    {
        SMmodelname = modelname;
        std::cout << "Siamese model " << SMmodelname << " selected\n";
    }
    else
    {
        std::cout << modelname << " not available\n";
        exit(0);
    }
    
    return true;
}

int SiameseDim()
{
    if(SMmodelname == "MOTRes50u_dis")
    {
        return 129;
    }
    else
    {
        return 128;
    }
}

int maxbatchimsize = 32;//64;
void get_siamese_features_imvec(const std::vector<cv::Mat>& ims, std::vector<std::vector<float>>& ft)
{
    if(snet == std::shared_ptr<SiameseNet>())
    {
        load_smnet();
    }

    ft.clear();

    for(int start = 0; start < ims.size(); start += maxbatchimsize)
    {
        int nrest = ims.size() - start;
        if(nrest > maxbatchimsize)
        {
            nrest = maxbatchimsize;
        }

        std::vector<at::Tensor> tsim;
        for(int i=0; i<nrest; i++)
        {
            cv::Mat imsized;
            if(ims[start + i].cols != SiameseImwidth || ims[start + i].rows != SiameseImheight)
            {
                cv::resize(ims[start + i], imsized, cv::Size(SiameseImwidth, SiameseImheight));
            }
            else
            {
                imsized = ims[start + i];
            }
            tsim.push_back(im2data(imsized).unsqueeze(0));
        }

        auto data_t = torch::cat(tsim).cuda();
        //std::cout << data_t.sizes() << std::endl;

        auto embeds = snet->forward_one(data_t);
        embeds = embeds.view({embeds.size(0), -1}).cpu();

        //std::cout << embeds.sizes() << std::endl;
        auto embeds_a = embeds.accessor<float,2>();

        for(int i=0; i<nrest; i++)
        {
            std::vector<float> xf;
            for(int j = 0; j< embeds.size(1); j++)
            {
                xf.push_back(embeds_a[i][j]);
            }
            ft.push_back(xf);
        }
    }
}

at::Tensor imcontext2data(cv::Mat im, std::vector<float>& boxdata, int maxobjs = -1)
{
    if(maxobjs>0)
    {
        int nj =  maxobjs - boxdata.size()/4;
        for(int j=0; j < nj; j++)
        {
            boxdata.push_back(-1);
            boxdata.push_back(-1);
            boxdata.push_back(-1);
            boxdata.push_back(-1);
        }
    }
    auto tdata_im = torch::cat({im2data(im).view(-1), 
                                        torch::from_blob(boxdata.data(), {boxdata.size()}, torch::kFloat).clone()});
    return tdata_im;
}

void compute_siamese_features_for_impatches(cv::Mat im, std::vector<TPosition>& tps)
{
    if(snet == std::shared_ptr<SiameseNet>())
    {
        load_smnet();
    }
    
    if(snet->multiboxes())
    {        
        std::vector<std::vector<float>> patches;  
        std::vector<int> valid_idxs, invalid_idxs;
        for(int i=0; i<tps.size(); i++)
        {
            TPosition p = tps[i];
                        
            float xmin = p.xmin();
            if (xmin < 0) xmin = 0;                                    
            float xmax = p.xmax();
            if (xmax > im.cols) xmax = im.cols;
            
            float ymin = p.ymin();
            if (ymin < 0) ymin = 0;
            float ymax = p.ymax();
            if (ymax > im.rows) ymax = im.rows;
            
            if(xmin < xmax && ymin < ymax)
            {
                std::vector<float> v = {xmin, ymin, xmax - xmin, ymax - ymin};
                patches.push_back(v);
                valid_idxs.push_back(i);
            }
            else
            {
                invalid_idxs.push_back(i);
            }                        
        }
        
        std::vector<std::vector<float>> fts(tps.size());

        if(valid_idxs.size()>0)
        {
            std::vector<cv::Mat> imcontexts;
            std::vector<std::vector<std::vector<float>>> boxes;
            split_im2contexts(im, patches, SiameseImheight, SiameseImwidth, imcontexts, boxes);
            
            for(int j=0; j<imcontexts.size(); j++)
            {
                std::vector<float> boxdata;
                std::vector<int> patchids;

                for(auto& b: boxes[j])
                {
                    boxdata.push_back(b[1]);
                    boxdata.push_back(b[2]);
                    boxdata.push_back(b[3]);
                    boxdata.push_back(b[4]);
                    patchids.push_back(b[0]);  //valid patch index                  
                }
                
                at::Tensor tq = imcontext2data(imcontexts[j], boxdata); 
                tq = tq.unsqueeze(0).cuda();
                at::Tensor embeds = snet->forward_one(tq).cpu();
                
                auto embeds_a = embeds.accessor<float,2>();
                
                for(int k=0; k<patchids.size(); k++)
                {
                    int pid = valid_idxs[patchids[k]];
                    for(int q=0; q< embeds.size(1); q++)
                    {
                        fts[pid].push_back(embeds_a[k][q]);
                    }
                }
            }
        }
        
        if(invalid_idxs.size()>0)
        {
            //fake features
            cv::Mat imfake = 128*cv::Mat::ones(SiameseImwidth, SiameseImheight, CV_8UC3);
            std::vector<float> boxdata = {0, 0, SiameseImwidth-1, SiameseImheight-1};
            
            at::Tensor tq = imcontext2data(imfake, boxdata); 
            tq = tq.unsqueeze(0).cuda();
            at::Tensor embeds = snet->forward_one(tq).cpu();
                
            auto embeds_a = embeds.accessor<float,2>();
            for(auto& pid: invalid_idxs)
            {
                for(int q=0; q< embeds.size(1); q++)
                {
                    fts[pid].push_back(embeds_a[0][q]);
                }
            }
        }
        
        for(int i=0; i<tps.size(); i++)
        {
            TPosition p = tps[i];
            
            std::shared_ptr<SiameseFeature> papr(new SiameseFeature);
            papr->name = SiameseFeatureName();
            
            papr->sf.push_back(fts[i]);
            
            p.features()[SiameseFeatureName()] = papr;
        }
    }
    else
    {
        //crop one image per each box
        std::vector<cv::Mat> imv;

        //get a batch of input images for the siamese net
        for(int i=0; i<tps.size(); i++)
        {
            TPosition p = tps[i];
            
            std::shared_ptr<SiameseFeature> papr(new SiameseFeature);
            papr->name = SiameseFeatureName();
            cv::Mat imcrop;
            
            int xmin = p.xmin();
            if (xmin < 0) xmin = 0;
            int xmax = p.xmax();
            if (xmax >= im.cols) xmax = im.cols -1;
            int ymin = p.ymin();
            if (ymin < 0) ymin = 0;
            int ymax = p.ymax();
            if (ymax >= im.rows) ymax = im.rows - 1;
            
            if(xmin < xmax && ymin < ymax)
            {
                //cropping
                im(cv::Rect2d(cv::Point2d(xmin, ymin), cv::Point2d(xmax, ymax))).copyTo(imcrop);
                
                //resize to match the input of siamese net
                try
                {
                    cv::resize(imcrop, imcrop, cv::Size(SiameseImwidth, SiameseImheight));
                }
                catch( cv::Exception& e )
                {
                    const char* err_msg = e.what();
                    std::cout << "failed resizing for siamese: " << err_msg << std::endl;
                    //create a uniform image
                    imcrop = cv::Mat(SiameseImwidth, SiameseImheight, CV_8UC3);
                    int xc = (xmin + xmax)/2;
                    int yc = (ymin + ymax)/2;
                    cv::Vec3b v = im.at<cv::Vec3b>(yc,xc);
                    imcrop.setTo(v);
                }
            }
            else
            {
                imcrop = 128*cv::Mat::ones(SiameseImwidth, SiameseImheight, CV_8UC3);
            }
                              
            imv.push_back(imcrop);            

            p.features()[SiameseFeatureName()] = papr;
        }

        if(imv.size()>0)
        {
            //call simese batch
            std::vector<std::vector<float>> fts;
            get_siamese_features_imvec(imv, fts);

            for(int i=0; i<imv.size(); i++)
            {
                if(fts[i].size()>0)
                {
                    std::shared_ptr<SiameseFeature> papr = std::static_pointer_cast<SiameseFeature>(tps[i].features()[SiameseFeatureName()]);
                    papr->sf.push_back(fts[i]);
                    //papr->temps.push_back(imv[i]);
                }
            }
        }    
    }
}

void siamese_sim_batch(std::vector<std::vector<float>*>& fvec1, std::vector<std::vector<float>*>& fvec2,
                       std::vector<float>& fsim)
{
    if(snet == std::shared_ptr<SiameseNet>())
    {
        load_smnet();
    }

    fsim.resize(fvec1.size());
    const int maxbatchsize = 1024;

    for(int m = 0; m<fvec1.size(); m += maxbatchsize)
    {
        int bsize = fvec1.size() - m;
        if(bsize > maxbatchsize)
        {
            bsize = maxbatchsize;
        }

        std::vector<at::Tensor> dat1, dat2;

        for(int i=0; i<bsize; i++)
        {
            auto f1 = torch::from_blob(fvec1[m+i]->data(), {1, (unsigned int)fvec1[m+i]->size()}, torch::kFloat);
            dat1.push_back(f1);

            auto f2 = torch::from_blob(fvec2[m+i]->data(), {1, (unsigned int) fvec2[m+i]->size()}, torch::kFloat);
            dat2.push_back(f2);
        }

        auto emb1 = torch::cat(dat1).cuda();
        auto emb2 = torch::cat(dat2).cuda();

        auto emsim = snet->embedded_sim(emb1, emb2);

        auto emsim_cpu = emsim.cpu();
        auto emsim_a = emsim_cpu.accessor<float,2>();
        for(int i=0; i<bsize; i++)
        {
            fsim[m+i] = emsim_a[i][0];
        }
    }
}

double minSiameseDis(std::shared_ptr<SiameseFeature> track_f, std::shared_ptr<SiameseFeature> pos_f,  int& imin)
{
    double emin = -1;
    imin = -1;

    if(!pos_f->sf.empty() && !track_f->sf.empty())
    {
        std::vector<std::vector<float>*> fvec1, fvec2;
        std::vector<float> fsim, fdis;

        for(int i=0; i< track_f->sf.size(); i++)
        {
            fvec1.push_back(&track_f->sf[i]);
            fvec2.push_back(&pos_f->sf[0]);
        }

        siamese_sim_batch(fvec1, fvec2, fsim);        

        //invert similarity to dissimilarity
        fdis.resize(fsim.size());
        for(int i=0; i<fsim.size(); i++)
        {
            fdis[i] = 100*(1 - fsim[i]);

            if(fdis[i]<0) fdis[i] = 0;
        }

        for(int i=0; i< track_f->sf.size(); i++)
        {
            if(emin<0 || fdis[i] < emin)
            {
                emin = fdis[i];
                imin = i;
            }
        }

        if(emin >= 0)
        {
            return emin;
        }
    }

    return -1;
}
