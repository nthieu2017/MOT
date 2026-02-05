#include "tsformer.h"
#include "json_utils.h"
#include <random>
#include "tracksetsim.h"
#include <torch/nn/parallel/data_parallel.h>
#include "validate_tsetnet.h"
#include "trackvisualizer.h"
#include <QDir>
#include <QJsonArray>
#include <QJsonDocument>

extern std::default_random_engine generator;

std::shared_ptr<TSFormer> createTSFormerA_base(QJsonObject io_parms, std::string& basenetfile, const std::string defaultchkpointfile, 
                                               int _d=140, int _num_encode_layers=12, int _num_decode_layers=12, int _indim=3)
{
    std::shared_ptr<TSFormer> basenet;
                
    if(io_parms["hasbase"].toBool()==true)
    {            
        basenet = std::shared_ptr<TSFormer>(new TSFormerA(_d, _num_encode_layers, _num_decode_layers, _indim));
    }
    else
    {
        QJsonObject parms;        
        if(basenetfile.empty()) 
        {
            basenetfile = defaultchkpointfile;
        }
        else
        {
            std::cout << "used the provided basenet:" << basenetfile << std::endl;
        }
        loadTSFormer(basenetfile, basenet, parms);            
    }
    return basenet;
}

std::shared_ptr<TSFormer> createTSFormer(std::string netmodel, QJsonObject& io_parms)
{            
    int use_motion = 1;
    int use_appearance = 0;
    bool use_size = false;
    std::string basenetfile;
    std::string appfeature;
        
    get_parameter_json(io_parms, "basenetfile", basenetfile);
    
    std::shared_ptr<TSFormer> snet;
    
    //motion only
    if(netmodel== "TSF_140_6")
    {
        snet = std::shared_ptr<TSFormer>(new TSFormerA(140, 6, 6));  
    }
    else if(netmodel== "TSF_140_12_6")
    {
        snet = std::shared_ptr<TSFormer>(new TSFormerA(140, 12, 6));  
    }
    else if(netmodel== "TSF_140_12_0")
    {
        snet = std::shared_ptr<TSFormer>(new TSFormerA(140, 12, 0));  
    }
    else if(netmodel== "TSF_140_12_2")
    {
        snet = std::shared_ptr<TSFormer>(new TSFormerA(140, 12, 2));  
    }
    else if(netmodel== "TSF_140_18_2")
    {
        snet = std::shared_ptr<TSFormer>(new TSFormerA(140, 18, 2));  
    }
    else if(netmodel== "TSF_140_6_12")
    {
        snet = std::shared_ptr<TSFormer>(new TSFormerA(140, 6, 12));  
    }
    else if(netmodel== "TSF_256_12")
    {
        snet = std::shared_ptr<TSFormer>(new TSFormerA(256, 12, 6, 3, 1024, 8));  
    }
    else if(netmodel== "TSFB_140_6")
    {
        snet = std::shared_ptr<TSFormer>(new TSFormerB(140, 6, 6));  
    }
    else if(netmodel== "TSFC_140_12")
    {
        snet = std::shared_ptr<TSFormer>(new TSFormerC(140, 12, 256));  
    }
    else if(netmodel== "TFS_MixRes50_140_6")
    {
        use_appearance = 1;        
        appfeature = "SiameseMixRes50_dis";
        use_motion = 0;
        
        snet = std::shared_ptr<TSFormer>(new TSFormerA(140, 6,6, 129)); //128 + 1        
    }
    else if(netmodel== "TSFuser_MixRes50_140_6")
    {
        use_appearance = 1;        
        appfeature = "SiameseMixRes50_dis";
        
        std::shared_ptr<TSFormer> basenet = createTSFormerA_base(io_parms, basenetfile, "backup/TSF_140_6mix/best_model.pt",
                                               140, 6, 6);    
        basenet->eval();
        snet = std::shared_ptr<TSFormer>(new TSFuser(basenet, 240, 6, 6, 131));  //131 = 128 + 3       
    }
    else if(netmodel== "TSFuser_AVrgb_140_6")
    {
        use_appearance = 1;        
        appfeature = AVrgb_STR;
        
        std::shared_ptr<TSFormer> basenet = createTSFormerA_base(io_parms, basenetfile, "backup/TSF_140_6mix/best_model.pt",
                                               140, 6, 6);                        
        basenet->eval();
        snet = std::shared_ptr<TSFormer>(new TSFuser(basenet, 240, 6, 6, 6));  //6 = 3 + 3       
    }    
    else if(netmodel== "TSF_140_6AVrgb")
    {
        use_appearance = 1;        
        appfeature = AVrgb_STR;
        snet = std::shared_ptr<TSFormer>(new TSFormerA(140, 6, 6, 6));  
    }
    else if(netmodel== "Cluster_140_6")
    {
        snet = std::shared_ptr<TSFormer>(new TSCluster(140, 6, 6));  
    }
    else if(netmodel== "Querier_140_6")
    {
        use_appearance = 1; 
        appfeature = Online_RAW224x224_STR;
        snet = std::shared_ptr<TSFormer>(new TSQuerier(140, 6, 6));  
    }
    else if(netmodel== "MotAppQuerier_240_666")
    {
        QJsonObject modelspecifics = io_parms["model_specifics"].toObject();
        int MotAppQuerier_useapp = 0;
        get_parameter_json(modelspecifics, "MotAppQuerier_useapp", MotAppQuerier_useapp, true);
        int MotAppQuerier_usemot = 1;
        get_parameter_json(modelspecifics, "MotAppQuerier_usemot", MotAppQuerier_usemot, true);
        bool MotAppQuerier_frozenmot = false;
        get_parameter_json(modelspecifics, "MotAppQuerier_frozenmot", MotAppQuerier_frozenmot, true);
        if(MotAppQuerier_useapp == 1)
        {
            //compute Siamese net features in real-time,
            use_appearance = 1; 
            appfeature = Online_RAW224x224_STR;
        }
        else if(MotAppQuerier_useapp == 2)
        {
            //use precomputed appearance features
            use_appearance = 1; 
            appfeature ="SiameseMixRes50_dis";
        }
        snet = std::shared_ptr<TSFormer>(new MotAppQuerier(MotAppQuerier_useapp, MotAppQuerier_usemot, MotAppQuerier_frozenmot, 240, 6, 6, 6));  
    }
    else if(netmodel== "ClusterB_240_666")
    {
        QJsonObject modelspecifics = io_parms["model_specifics"].toObject();
        int MotAppQuerier_useapp = 0;
        get_parameter_json(modelspecifics, "MotAppQuerier_useapp", MotAppQuerier_useapp, true);
        int MotAppQuerier_usemot = 1;
        get_parameter_json(modelspecifics, "MotAppQuerier_usemot", MotAppQuerier_usemot, true);
        bool MotAppQuerier_frozenmot = false;
        get_parameter_json(modelspecifics, "MotAppQuerier_frozenmot", MotAppQuerier_frozenmot, true);
        if(MotAppQuerier_useapp == 1)
        {
            //compute Siamese net features in real-time,
            use_appearance = 1; 
            appfeature = Online_RAW224x224_STR;
        }
        else if(MotAppQuerier_useapp == 2)
        {
            //use precomputed appearance features
            use_appearance = 1; 
            appfeature ="SiameseMixRes50_dis";
        }
        snet = std::shared_ptr<TSFormer>(new TSClusterB(MotAppQuerier_useapp, MotAppQuerier_usemot, MotAppQuerier_frozenmot, 240, 6, 6, 6));  
    }
    else
    {
        std::cout << "unrecognized net model\n";
        exit(0);
    }
    
    io_parms["use_motion"] = use_motion;
    io_parms["use_appearance"] = use_appearance;
    io_parms["use_size"] = use_size;
    io_parms["basenetfile"] = QString::fromStdString(basenetfile);
    io_parms["appfeature"] = QString::fromStdString(appfeature);
    
    return snet;
}

void saveTSFormer(std::string model_path, std::shared_ptr<TSFormer> snet, QJsonObject parms)
{
    torch::serialize::OutputArchive sarchive, out_archive;
    snet->save(sarchive);
    out_archive.write("model", sarchive);
    
    if(snet->hasbase() && snet->base() != std::shared_ptr<TSFormer>())
    {
        torch::serialize::OutputArchive basearchive;
        snet->base()->save(basearchive);
        out_archive.write("base", basearchive);
    }

    QJsonDocument jsonDoc(parms);
    QString jsonString = jsonDoc.toJson(QJsonDocument::Indented);
    out_archive.write("params", jsonString.toStdString());

    out_archive.save_to(model_path);
}

int loadTSFormer(std::string model_path, std::shared_ptr<TSFormer>& snet, QJsonObject& parms, bool create_newmodel)
{
    std::cout << "loading " << model_path << std::endl;
    torch::serialize::InputArchive in_archive, sarchive;
    in_archive.load_from(model_path);

    in_archive.read("model", sarchive);        

    torch::IValue pval;
    in_archive.read("params", pval);
    std::string paramstr = pval.toStringRef();
    //std::cout << paramstr << std::endl;
    //exit(0);

    QJsonDocument d = QJsonDocument::fromJson(QString::fromStdString(paramstr).toUtf8());
    parms = d.object();
    
    torch::serialize::InputArchive basearchive;
    bool hasbase = in_archive.try_read("base", basearchive);
    parms["hasbase"] = hasbase;    

    std::string netmodel =  parms["netmodel"].toString().toStdString();
    if(netmodel.length()>0)
    {
        if(create_newmodel)
        {
            snet = createTSFormer(netmodel, parms);                        
            
            if(hasbase)
            {                
                snet->base()->load(basearchive);
                snet->base()->eval();
                std::cout << "loaded the embeded basenet\n";
            }
        }
        snet->load(sarchive);
        return 0;
    }
    else
    {
        std::cout << "netmodel missing\n";
        return 1;
    }
}

//get object indexes from trackset data x
//queryselect = 1:  objects in the last frame selected
//queryselect = 0:  select objects in randomly selcted frame 
//queryselect = -1:  objects are randomly selected (not neccesary from the same frame)
void getframe_objidx(torch::Tensor x, const int indim, std::vector<torch::Tensor>& tmidxs, std::vector<torch::Tensor>& ftms, int& nidxmax, 
                     int queryselect)
{
    int nb = x.size(0);
    nidxmax = 0;    
    tmidxs.clear();
    ftms.clear();
    for(int u = 0; u < nb; u++)
    {
        auto data_s = x.slice(0, u, u+1).squeeze(0).view({-1,indim});
        //std::cout << "data_s:" << data_s.sizes() << std::endl;        

        //extract time stamps
        auto tm_s =  data_s.slice(1,0,1);    

        torch::Tensor ftm_idx, ftm;
        
        //std::cout << "queryselect=" << queryselect << std::endl;

        if (queryselect==-1)
        {
            auto tms_idx = torch::nonzero_numpy((tm_s>=0).to(torch::kFloat))[0];
            std::vector<int64_t> qidx;
            int nsample = tms_idx.size(0);
            if (nsample>1)
            {
                int querynum = std::uniform_int_distribution<int>(1, nsample-1)(generator);
                std::vector<int> idxvec(nsample);
                for(int i=0; i<nsample; i++) idxvec[i] = i;
                std::shuffle(idxvec.begin(), idxvec.end(), generator);
                for (int i=0; i< querynum; i++) qidx.push_back(idxvec[i]);
            }
            else
            {
                qidx.push_back(0);
            }
            //std::cout << "qidx=" << qidx << std::endl;
            //std::cout << "tms_idx=" << tms_idx << std::endl;
            auto tsqidx = torch::from_blob(qidx.data(),{qidx.size()}, torch::kLong).clone();
            //std::cout << "tsqidx=" << tsqidx << std::endl;
            ftm_idx = tms_idx.index(tsqidx);
            //std::cout << "ftm_idx=" << ftm_idx << std::endl;  
            tmidxs.push_back(ftm_idx);
        }
        else
        {
            if(queryselect==1)
            {
                //get the last frame objects
                ftm = tm_s.max();
            }
            else
            {
                auto tms_idx = torch::nonzero_numpy((tm_s>=0).to(torch::kFloat))[0];
                //std::cout << "tms_idx:" << tm_s.index(tms_idx).view({1,-1}) << std::endl;
                ftm  = tm_s.index(tms_idx[std::uniform_int_distribution<int>(0, tms_idx.size(0)-1)(generator)]);
            }

            ftm_idx = torch::nonzero_numpy(torch::logical_and(tm_s>=0 , tm_s == ftm).to(torch::kFloat))[0]; 
            tmidxs.push_back(ftm_idx);
            ftms.push_back(ftm);
        }

        auto nidx = ftm_idx.numel();
        //std::cout << "ftm_idx:" << ftm_idx << std::endl;
        if(nidxmax < nidx)
        {
            nidxmax = nidx;
        }
        //std::cout << "nidx=" << nidx << std::endl;        

    }
    
    //std::cout << "nidxmax=" << nidxmax << std::endl;
}

void getembeds_byindx(torch::Tensor embeds, std::vector<torch::Tensor> tmidxs, int nidxmax, torch::Tensor& lfembeds, torch::Tensor& qmask)
{
    int nb = embeds.size(1);
    //std::cout << "embeds size=" << embeds.sizes() << std::endl;

    std::vector<torch::Tensor> lfemb_vec;
    //select by index and add zeros to make all tensors have the same size
    std::vector<torch::Tensor> qmask_vec;
    for(int u = 0; u < nb; u++)
    {
        auto emb_s = embeds.slice(1,u, u+1);
        //std::cout << "emb_s:" << emb_s.sizes() << std::endl;
        
        auto lfemb = emb_s.index(tmidxs[u]);
        //std::cout << "lfemb:" << lfemb.sizes() << std::endl;
        
        int nu = lfemb.size(0);
        if(nu < nidxmax)
        {
            lfemb = torch::cat({lfemb, 
                         torch::zeros({nidxmax - nu,1, lfemb.size(2)}).to(torch::kFloat).cuda()}, 0);
        }
        //std::cout << "lastframe_embs[u] size=" << lfemb.sizes() << std::endl;
        lfemb_vec.push_back(lfemb);

        auto qm = torch::cat({torch::zeros({1, nu}), torch::ones({1, nidxmax - nu})}, 1).to(torch::kBool).cuda();
        qmask_vec.push_back(qm);
    }

    lfembeds = torch::cat(lfemb_vec, 1);
    //std::cout << "lfembeds size=" << lfembeds.sizes() << std::endl;
    qmask = torch::cat(qmask_vec, 0);
    //std::cout << "qmask size=" << qmask.sizes() << std::endl;
}

std::vector<torch::Tensor> get_crossattention(torch::Tensor enc_out, torch::Tensor dec_out, std::vector<torch::Tensor> tmidxs)
{
    //dec_out    : nb x d_model x (nidmax+1)
    //enc_out    : nb x nmax x d_model
    
    int nb = enc_out.size(0);
    auto attn = torch::matmul(enc_out, dec_out);                  // nb x nmax x (nidmax+1)
    //std::cout << "attn size=" << attn.sizes() << std::endl;

    std::vector<torch::Tensor> qscores_vec;
    for (int u=0; u<nb; u++)
    {
        //output dot-product scores for each scene separately
        auto attn_s = attn.slice(0, u, u+1).squeeze(0);           // nmax x (nidmax+1)
        //std::cout << "dotpr size=" << dotpr.sizes() << std::endl;
        //std::cout << "idx:" << tmidxs[u] << std::endl;
        int nu = tmidxs[u].numel();
        int no = attn_s.size(1);
        //get back the original valid queries and the outlier
        attn_s = torch::cat({attn_s.slice(1,0,nu), attn_s.slice(1,no-1,no)}, 1);
        //std::cout << "attn_s size=" << attn_s.sizes() << std::endl;            
        //auto qscore_s = attn_s.softmax(1);            
        //std::cout << "qscores=" << qscores << std::endl;
        qscores_vec.push_back(attn_s);        //raw score of dot product
    }

    return qscores_vec;
}

void get_target_scores(at::Tensor vlab, at::Tensor pos_idx, at::Tensor qindxs, at::Tensor& target_scores_org, at::Tensor& target_scores)
{
    int nq = qindxs.numel();
    int ns = pos_idx.numel();


    auto lab_s = vlab.index(pos_idx).view({-1,1}).repeat({1,nq});
    auto lab_q = vlab.index(qindxs).view({1,-1}).repeat({ns,1});                                                                        
    //td::cout << "lab_s:\n" << lab_s << std::endl;
    //std::cout << "lab_q:\n" << lab_q << std::endl;                                                            


    target_scores_org = (lab_s == lab_q).to(torch::kFloat);
    auto target_scores_outlier = 1 - target_scores_org.sum(1).view({-1,1});
    target_scores = torch::cat({target_scores_org, target_scores_outlier}, 1);
}

at::Tensor DiceLoss(at::Tensor scores, at::Tensor targets, double smooth=0.1)
{
    auto intersect = torch::sum(scores * targets, 0);
    //std::cout << "intersect=" << intersect << std::endl;
    auto y_sum = torch::sum(targets * targets, 0);
    auto z_sum = torch::sum(scores * scores, 0);
    auto loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth);
    loss = 1 - loss;
    //std::cout << "loss=" << loss << std::endl;
    return loss.mean();
}

void test_tsformer(std::shared_ptr<TSFormer> snet, int multigpu, int batchsize, bool allow_timeconflict,
                   std::vector<std::vector<float>>& xtest, std::vector<std::vector<float>>& ytest_full, std::vector<std::string>& testbinfiles,
                     float& err, float& recall, float& precision, float& iou, float& edice, float& successrate)
{
    snet->eval();    

    std::vector<std::vector<float>> ytest;
    for(int i=0; i< ytest_full.size(); i++)
    {
        std::vector<float> yt(ytest_full[i].size()/YLABDIM);
        for(int j=0; j < yt.size(); j++)
        {
            yt[j] = ytest_full[i][YLABDIM*j];
        }
        ytest.push_back(yt);
    }
    
    int ntest = ytest.size()>0 ? ytest.size() : testbinfiles.size();
    int indim = snet->input_dim();

    //std::cout << "xdim=" << xdim << std::endl;
    //std::cout << "indim=" << indim << std::endl;

    long long int Nerr = 0;                        //number of misclassified object instances
    long long int nc = 0;                          //total of object instances
    long long int Nqu =0;                          //total number of queries
    double srecall = 0;                            //average recall per query
    double sprecision = 0;                            //average precision per query
    double siou = 0;                            //average iou per query
    
    int nsuccess = 0;                       //count of success scenes
    int nscenes = 0;
    
    double sdice = 0;                            //average dice loss per scene
    

    for(int n0 = 0; n0 < ntest; n0 += batchsize)
    {
        //torch::NoGradGuard no_grad;
        
        int m = ntest - n0;
        if(m > batchsize)
        {
            m = batchsize;
        }
        
        //make a local copy of batch data
        std::vector<std::vector<float>> batch_xtest, batch_ytest;
        if(ytest.size()>0)
        {
            //all data in memory
            for(int i=0; i< m; i++)
            {
                batch_xtest.push_back(xtest[n0 + i]);
                batch_ytest.push_back(ytest[n0 + i]);
            }
        }
        else
        {
            for(int i=0; i< m; i++)
            {
                std::vector<float> xb, yb;
                bin2trackset(testbinfiles[n0 + i], xb, yb);                
                
                batch_xtest.push_back(xb);
                
                //select the track id only
                std::vector<float> yt(yb.size()/YLABDIM);
                for(int j=0; j < yt.size(); j++)
                {
                    yt[j] = yb[YLABDIM*j];
                }
                batch_ytest.push_back(yt);
            }
        }
            
            
        //std::cout << "m=" << m << std::endl;
        std::vector<at::Tensor> vx, vlab_vec;
        //determine the data max size
        int xdim_max = -1, ydim_max = -1;
        for(int i=0; i< m; i++)
        {
            if (xdim_max < (int) batch_xtest[i].size())
            {
                xdim_max = batch_xtest[i].size();
            }
            
            if (ydim_max < (int) batch_ytest[i].size())
            {
                ydim_max = batch_ytest[i].size();
            }
        }
        for(int i=0; i< m; i++)
        {
            //std::cout << "xdim=" << batch_xtest[i].size() << " ydim=" << batch_ytest[i].size() << std::endl;
            
            if (batch_xtest[i].size() == xdim_max)
            {
                auto ts = torch::from_blob(batch_xtest[i].data(),{1,batch_xtest[i].size()}, torch::kFloat).clone();
                vx.push_back(ts);
            }
            else
            {
                std::vector<float> tmp_x(xdim_max, -1);
                for (int j=0; j< batch_xtest[i].size(); j++)
                {
                    tmp_x[j] = batch_xtest[i][j];
                }
                auto ts = torch::from_blob(tmp_x.data(),{1,tmp_x.size()}, torch::kFloat).clone();
                vx.push_back(ts);
            }
            
            if(batch_ytest[i].size() == ydim_max)
            {
                auto tlab = torch::from_blob(batch_ytest[i].data(),{1,batch_ytest[i].size(), 1}, torch::kFloat).clone();
                vlab_vec.push_back(tlab);
            }
            else
            {
                std::vector<float> tmp_y(ydim_max, -1);
                for (int j=0; j< batch_ytest[i].size(); j++)
                {
                    tmp_y[j] = batch_ytest[i][j];
                }                                    
                auto tlab = torch::from_blob(tmp_y.data(),{1,tmp_y.size(), 1}, torch::kFloat).clone();
                vlab_vec.push_back(tlab);
            }
        }

        auto xtns = torch::cat(vx).cuda();
        //std::cout << "xtns size=" << xtns.sizes() << std::endl;
        
        std::vector<at::Tensor> qhardmax_vec, quidxs_vec, realdataidxs_vec, realqscores_vec, qlab_vec;
        if(allow_timeconflict)
        {
            qhardmax_vec = snet->lastframe_query(xtns, quidxs_vec, realdataidxs_vec, realqscores_vec, qlab_vec);      
        }
        else
        {
            qhardmax_vec = snet->lastframe_query_notimeconflict(xtns, quidxs_vec, realdataidxs_vec, realqscores_vec, qlab_vec);                     
        }
        
        for(int i=0; i< m; i++)
        {   
            //i-th track set            
            auto vlab = vlab_vec[i].squeeze(0).cuda();
            auto pos_idx = realdataidxs_vec[i];            //get the indexes of valid data samples
            
            int nq = quidxs_vec[i].numel();                //number of queries
            int ns = pos_idx.numel();                      //number of valid data samples
            if(ns<=1) continue;
            
            at::Tensor target_scores_org, target_scores;
            get_target_scores(vlab, pos_idx, quidxs_vec[i], target_scores_org, target_scores);            
            //std::cout << "target_scores:\n" << target_scores << std::endl;            
                        
            torch::Tensor qscores = realqscores_vec[i];
            //std::cout << "qscores:\n" << qscores << std::endl;
                        
            auto qhardmax = qhardmax_vec[i];
            //std::cout << "qhardmax:\n" << qhardmax << std::endl;
            auto qhardmax_org = qhardmax.slice(1,0,nq);
            
            auto hardclass_err = (qhardmax != target_scores).any(1).to(torch::kFloat).sum();
            //std::cout << "hardclass_err:" << hardclass_err << std::endl;
            int ner = hardclass_err.item<float>();
            Nerr += ner;
            
            if(ner==0)
            {
                nsuccess++;
            }
            
            //recall
            auto npos = target_scores_org.sum(0);
            auto correct_detects = (target_scores_org*qhardmax_org).sum(0);
            //std::cout << "correct_detects:\n" << correct_detects << std::endl;
            auto recall = (0.01 + correct_detects) / (0.01 + npos);
            //std::cout << "npos:\n" << npos << std::endl;
            //std::cout << "recall:\n" << recall << std::endl;
            srecall += recall.sum().item<float>();            
            
            //precision
            auto declared_pos = qhardmax_org.sum(0);
            auto precision = (0.01 + correct_detects) / (0.01 + declared_pos);
            //std::cout << "precision:\n" << precision << std::endl;
            sprecision += precision.sum().item<float>();
            
            //iou
            auto iou = (0.01 + correct_detects) / (0.01 + declared_pos + npos - correct_detects);
            //std::cout << "iou:\n" << iou << std::endl;
            siou += iou.sum().item<float>();
            
            //soft classification loss
            auto soft_qscores = qscores.softmax(1);
            //std::cout << "soft_qscores:\n" << soft_qscores << std::endl;
            //at::Tensor tmaxscore,tmaxindxs;
            //std::tie<at::Tensor, at::Tensor>(tmaxscore,tmaxindxs) = target_scores.max(1);
            //std::cout << "tmaxindxs:\n" << tmaxindxs << std::endl;            
            
            //torch::nn::CrossEntropyLoss cef;
            //auto ce_loss = cef->forward(soft_qscores, tmaxindxs);
            //std::cout << "ce_loss:" << ce_loss.item<float>() << std::endl;
            
            //dice loss
            auto dice_loss = DiceLoss(soft_qscores.slice(1,0,nq), target_scores_org);                                        
            //std::cout << "dice_loss:" << dice_loss.item<float>() << std::endl;
            sdice += dice_loss.item<float>();
            
            nscenes++;
            Nqu += nq;
            nc += ns;
        }
        
        int np = 100*n0/ntest;
        std::cout << np << "%.. done";
        std::cout << "\r" << std::flush;

    }

    //std::cout << "Nfn=" << Nfn << " Nfp=" << Nfp << " nc=" << nc << std::endl;
    //exit(0);

    err = 100.0*Nerr/nc;     
    recall = 100*srecall/Nqu;
    precision = 100*sprecision/Nqu;
    iou = siou/Nqu;
    edice = sdice/nscenes;

    successrate = 100.0*nsuccess/nscenes;
}

std::vector<at::Tensor> TSFormer::queryloss(at::Tensor data, at::Tensor lab_full, std::string& msg)
{
    std::vector<at::Tensor> loss_vec;
    
    int nb = data.size(0);
    //std::cout << "nb=" << nb << std::endl;
    lab_full = lab_full.view({nb, -1, YLABDIM});
    auto lab = lab_full.slice(2,0,1);
    //auto gt_vxy = lab_full.slice(2,1,3);
    //auto gt_xy0 = lab_full.slice(2,3,5);
    //std::cout << "data size=" << data.sizes() << std::endl;

    //std::cout << "lab size=" << lab.sizes() << std::endl;
    //std::cout << lab[1].t() << std::endl;
    //std::cout << gt_vxy[1].t() << std::endl;

    auto non_neg = (lab >= 0).to(torch::kFloat);        //selects valid non-negative labels. labels -1 are the padded values

    torch::Tensor out_mask,qmask;
    std::vector<torch::Tensor> tmidxs;
    torch::Tensor embeds, decs;
    auto qscores_vec  = forward_mask(data, out_mask,embeds, tmidxs, qmask, decs, queryselect);
    //std::cout << "out_mask=" << out_mask[1].view({1,-1}) << std::endl;
    //std::cout << "qscores_vec=" << qscores_vec.size() << std::endl;
    
    std::vector<at::Tensor> err_vec,  ce_loss_vec, dice_loss_vec;
    
    //std::cout << "num_extra_loss=" << num_extra_loss() << std::endl;
    std::vector<std::vector<at::Tensor>> extra_loss_vecs(num_extra_loss());
    std::vector<at::Tensor> extra_loss_means(num_extra_loss());

    for(int u = 0; u < nb; u++)
    {
        //std::cout << "u=" << u << std::endl;
        auto non_neg_s = non_neg.slice(0, u, u+1).squeeze(0);
        //auto data_s = data.slice(0, u, u+1).squeeze(0).view({-1,3});

        auto lab_s = lab.slice(0, u, u+1).squeeze(0);
        //auto gt_v_s = gt_vxy.slice(0, u, u+1).squeeze(0);
        //auto gt_x0_s = gt_xy0.slice(0, u, u+1).squeeze(0);
        //std::cout << non_neg_s.sizes()  << std::endl;
        auto pos_idx = torch::nonzero_numpy(non_neg_s)[0];            //indexes of data samples
        //std::cout << "pos_idx size " << pos_idx.sizes()  << std::endl;

        //data_s = data_s.index(pos_idx);
        //gt_v_s = gt_v_s.index(pos_idx);
        //gt_x0_s = gt_x0_s.index(pos_idx);
        //lab_s = lab_s.index(pos_idx);

        int n = pos_idx.numel();
        int nq = tmidxs[u].numel();
        //std::cout << "n=" << n << "  nq=" << nq << std::endl;

        if(n<=1) continue;

        //auto embeds_s = embeds.slice(0, u, u+1).squeeze(0);                
        //embeds_s = embeds_s.index(pos_idx);
        //auto emb_dist = 2*torch::sigmoid(torch::cdist(embeds_s, embeds_s)) - 1;  //pair-wise distances                

        //auto labrep = lab_s.index(pos_idx).repeat({1, n});
        //std::cout << "labrep:" << labrep.sizes() << std::endl;
        //auto lab_diff = (labrep != (labrep.t()));
        //std::cout << "labdiff\n=" << lab_diff << std::endl;

        //auto emb_err = torch::mse_loss(emb_dist, lab_diff.to(torch::kFloat));
        //emb_loss_vec.push_back(emb_err.view({1}));

        //std::cout << "gt_v_s size=" << gt_v_s.sizes() << std::endl;
        //std::cout << "data_s size=" << data_s.sizes() << std::endl;               

        at::Tensor target_scores_org, target_scores;
        get_target_scores(lab_s, pos_idx, tmidxs[u], target_scores_org, target_scores);            
        //std::cout << "target_scores:\n" << target_scores << std::endl;            

        //model output
        torch::Tensor qscores = qscores_vec[u].index(pos_idx);
        //std::cout << "qscores:\n" << qscores << std::endl;

        //soft classification loss
        auto soft_qscores = qscores.softmax(1);
        //std::cout << "soft_qscores:\n" << soft_qscores << std::endl;
        at::Tensor tmaxscore,tmaxindxs;
        std::tie<at::Tensor, at::Tensor>(tmaxscore,tmaxindxs) = target_scores.max(1);
        //std::cout << "tmaxindxs:\n" << tmaxindxs << std::endl;            

        //torch::nn::CrossEntropyLoss cef;
        //auto ce_loss = cef->forward(soft_qscores, tmaxindxs);
        //torch::nn::NLLLoss cef;
        //auto ce_loss = cef->forward(soft_qscores.log(), tmaxindxs);
        torch::nn::CrossEntropyLoss cef;
        auto ce_loss = cef->forward(qscores, tmaxindxs);
        //std::cout << "ce_loss:" << ce_loss.item<float>() << std::endl;
        ce_loss_vec.push_back(ce_loss.view({1}));

        //dice loss
        auto dice_loss = DiceLoss(soft_qscores.slice(1,0,nq), target_scores_org);                                        
        //std::cout << "dice_loss:" << dice_loss.item<float>() << std::endl;
        dice_loss_vec.push_back(dice_loss.view({1}));
                
        auto seg_err = ce_loss + dice_loss;
        //std::cout << "ce_loss + dice_loss= " << seg_err << std::endl;
        
        auto extra_losses = extra_loss(u, data, embeds, lab_s, pos_idx, tmidxs[u]);    
        for(int i=0; i < num_extra_loss(); i++)
        {
            //std::cout << "extr_err=" << extra_losses[i] << std::endl;
            extra_loss_vecs[i].push_back(extra_losses[i].view({1}));
            seg_err += extra_losses[i].view({});
        }
        //std::cout << "seg_err=" << seg_err << std::endl;
        err_vec.push_back(seg_err.view({1}));
        //err_vec.push_back((seg_err + emb_err).view({1}));

    }       

    if(err_vec.empty())
    {
        return loss_vec;
    }

    auto loss_ce = torch::cat(ce_loss_vec).mean();
    auto loss_dice = torch::cat(dice_loss_vec).mean();

    auto loss = torch::cat(err_vec).mean();
    //std::cout << "loss=" << loss << std::endl;
    
    loss_vec.push_back(loss);
    loss_vec.push_back(loss_ce);
    loss_vec.push_back(loss_dice);
    
    for(int i=0; i < num_extra_loss(); i++)
    {
        loss_vec.push_back(torch::cat(extra_loss_vecs[i]).mean());
    }
    
    return loss_vec;
}

//query data using the objects in the last frame
//returns: 
//  qhardmax_vec:  ns x (nq+1) matrices containing the binary classification labels for each data sample and per each query object
//  quidxs_vec: indexes of query objects within data
//  realdata_idxs_vec: indexes of valid data samples (so fake padded data with negative time stamps will be excluded)
//  realqscores_vec: ns x (nq+1) matrices of query scores
//  qlab_vec: also classification labels (index of the assigned query)
std::vector<at::Tensor> TSFormer::lastframe_query(at::Tensor data, std::vector<at::Tensor>& quidxs_vec, std::vector<at::Tensor>& realdataidxs_vec,
                                                 std::vector<at::Tensor>& realqscores_vec, std::vector<at::Tensor>& qlab_vec)
{
    std::vector<at::Tensor> qhardmax_vec;    
    realdataidxs_vec.clear();
    realqscores_vec.clear();
    qlab_vec.clear();
    
    torch::Tensor out_mask, qmask;    
    torch::Tensor embeds, decs;
    auto qscores_vec = forward_mask(data, out_mask, embeds, quidxs_vec, qmask, decs, 1);   //last frame queries
    
    int m = out_mask.size(0);
    for(int i=0; i< m; i++)
    {   
        //i-th track set        
        auto non_neg_s = 1 - out_mask[i].view({-1,1}).to(torch::kFloat);
        auto pos_idx = torch::nonzero_numpy(non_neg_s)[0];            //get the indexes of valid data samples            

        torch::Tensor qscores = qscores_vec[i].index(pos_idx);        //query scores for real data samples
        //std::cout << "qscores:\n" << qscores << std::endl;

        at::Tensor qmaxscore,qmaxindxs;
        std::tie<at::Tensor, at::Tensor>(qmaxscore,qmaxindxs) = qscores.max(1);
        //std::cout << "qmaxscore:\n" << qmaxscore << std::endl;
        //std::cout << "qmaxindxs:\n" << qmaxindxs << std::endl;
        auto qhardmax = torch::zeros(qscores.sizes()).to(torch::kFloat).cuda();
        qhardmax = qhardmax.scatter(1,qmaxindxs.view({-1,1}).repeat({1,qscores.size(1)}),1);
        
        qhardmax_vec.push_back(qhardmax);
        realdataidxs_vec.push_back(pos_idx);   
        realqscores_vec.push_back(qscores);
        qlab_vec.push_back(qmaxindxs);
    }
    
    return qhardmax_vec;
}

float getrowsoftmax(cv::Mat qscoremat, cv::Mat qmask, int u, int& maxidx, double& maxscore)
{    
    int ncol = qscoremat.cols;      //nq + 1
    maxidx = -1;
    for(int v=0; v<ncol; v++)
    {
        if(qmask.at<uchar>(u,v)==0)
        {            
            if(maxidx == -1 || qscoremat.at<float>(u,v) > maxscore)
            {
                maxscore = qscoremat.at<float>(u,v);
                maxidx = v;
            }
        }
    }
    
    double sumscore = 0;
    for(int v=0; v<ncol; v++)
    {
        if(qmask.at<uchar>(u,v)==0)
        {
            sumscore += exp(qscoremat.at<float>(u,v) - maxscore);
        }        
    }
        
    auto softmaxval = 1./sumscore;
    return softmaxval;
}

std::vector<at::Tensor> TSFormer::lastframe_query_notimeconflict(at::Tensor data, 
                                                std::vector<at::Tensor>& quidxs_vec, std::vector<at::Tensor>& realdataidxs_vec,
                                                 std::vector<at::Tensor>& realqscores_vec, std::vector<at::Tensor>& qlab_vec)
{
    std::vector<at::Tensor> qhardmax_vec;    
    realdataidxs_vec.clear();
    realqscores_vec.clear();
    qlab_vec.clear();
    
    torch::Tensor out_mask, qmask;    
    torch::Tensor embeds, decs;
    auto qscores_vec = forward_mask(data, out_mask, embeds, quidxs_vec, qmask, decs, 1);   //last frame queries
    
    int m = out_mask.size(0);
    for(int i=0; i< m; i++)
    {   
        //i-th track set                     
        auto non_neg_s = 1 - out_mask[i].view({-1,1}).to(torch::kFloat);
        auto pos_idx = torch::nonzero_numpy(non_neg_s)[0];            //get the indexes of valid data samples     
        
        //extract time stamps
        auto data_s = data.slice(0, i, i+1).squeeze(0).view({-1,input_dim()});
        auto tm_s =  data_s.slice(1,0,1).index(pos_idx).view({-1});    
        //std::cout << "tm_s:" << tm_s.sizes() << std::endl;

        torch::Tensor qscores = qscores_vec[i].index(pos_idx).cpu();        //query scores for real data samples
        //std::cout << "qscores:" << qscores.sizes() << std::endl;
        int nq = quidxs_vec[i].numel();
        int ns = qscores.size(0);
        //std::cout << "nq=" << nq << std::endl;
        auto qscores_access = qscores.accessor<float,2>();
        
        cv::Mat qscoremat(ns, nq +1, CV_32F), qmask(ns, nq +1, CV_8U);
        std::map<float, std::list<int> > softmax2samples;
        std::vector<float> sftmaxvals(ns);
        std::vector<std::list<int>::iterator> queuelocations(ns);
        std::map<float, std::vector<int>> time2samples;
        std::vector<int64_t> cindxs(ns);
        for (int u=0; u<ns; u++)
        {
            for(int v=0; v<=nq; v++)
            {
                qscoremat.at<float>(u,v) = qscores_access[u][v];
                qmask.at<uchar>(u,v) = 0;
            }
            
            //compute softmax
            int maxidx; 
            double maxscore;
            float softmaxval = getrowsoftmax(qscoremat, qmask, u, maxidx, maxscore); 
            sftmaxvals[u] = softmaxval;
            softmax2samples[softmaxval].push_back(u);
            queuelocations[u] = softmax2samples[softmaxval].end();
            queuelocations[u]--;
            
            cindxs[u] = maxidx;
            
            float timestmp = tm_s[u].item<float>();
            time2samples[timestmp].push_back(u);
        }
        
        std::vector<int> outofqueue(ns, 0);
                
        while(! softmax2samples.empty())
        {
            //find the top of the queue with max softmax value
            std::map<float, std::list<int> >::reverse_iterator qurbegin = softmax2samples.rbegin();
            //std::cout << "softmaxval=" << qurbegin->first << " " << softmax2samples.begin()->first << std::endl;
            int sample_idx = -1;      
            float softmaxval = -1;
            std::vector<int> keystodelete;
            for(;qurbegin != softmax2samples.rend(); qurbegin++)
            {
                if(!qurbegin->second.empty())
                {
                    sample_idx = qurbegin->second.front();
                    softmaxval = qurbegin->first;
                    qurbegin->second.pop_front();
                    break;
                }
                
                if(qurbegin->second.empty())
                { 
                    keystodelete.push_back(qurbegin->first);
                }                                    
            }
            
            //clean up the empty queues
            for(auto &ky : keystodelete)
            {
                softmax2samples.erase(ky);
            }
            
            //std::cout << "sample_idx=" << sample_idx << " softmax=" << softmaxval << " c=" << cindxs[sample_idx] << std::endl;
            
            if(sample_idx <0)
            {
                break;
            }
            
            outofqueue[sample_idx] = 1;
            int sc = cindxs[sample_idx];
            
            //if not an outlier then recompute the softmax of the other samples in the same frame
            if (sc < nq)
            {                
                auto timestmp = tm_s[sample_idx].item<float>();
                for(auto& u1: time2samples[timestmp])
                {                    
                    if(! outofqueue[u1])
                    {
                        //update mask                       
                        qmask.at<uchar>(u1,sc) = 1;                        
                        
                        float softmaxval_old = sftmaxvals[u1];                        
                        int old_c = cindxs[u1];
                                                
                        //update softmax and class
                        int maxidx; 
                        double maxscore;
                        float softmaxval_new = getrowsoftmax(qscoremat, qmask, u1, maxidx, maxscore);  
                        cindxs[u1] = maxidx;
                        
                        //remove of the queue
                        softmax2samples[softmaxval_old].erase(queuelocations[u1]);
                        
                        //reinsert into the queue
                        sftmaxvals[u1] = softmaxval_new;
                        softmax2samples[softmaxval_new].push_back(u1);
                        queuelocations[u1] = softmax2samples[softmaxval_new].end();
                        queuelocations[u1]--;       
                        
                        //if(old_c!=cindxs[u1])
                        //{
                        //    std::cout << "(" << u1 << ", " <<tm_s[u1].item<float>() << ") old:" << old_c << ", " << softmaxval_old;
                        //    std::cout << " new:" << cindxs[u1] << "," << softmaxval_new << std::endl; 
                        //}
                    }                                                           
                }                                
            }                        
        }
        //std::cout << "queue processed\n";
        
        auto qmaxindxs = torch::from_blob(cindxs.data(),{cindxs.size()}, torch::kLong).clone().cuda();
        qscores = qscores.cuda();
        
        //at::Tensor qmaxscore,qmaxindxs;
        //std::tie<at::Tensor, at::Tensor>(qmaxscore,qmaxindxs) = qscores.max(1);
        //std::cout << "qmaxscore:\n" << qmaxscore << std::endl;
        //std::cout << "qmaxindxs:\n" << qmaxindxs << std::endl;
        
        auto qhardmax = torch::zeros(qscores.sizes()).to(torch::kFloat).cuda();
        qhardmax = qhardmax.scatter(1,qmaxindxs.view({-1,1}).repeat({1,qscores.size(1)}),1);
        //std::cout << "qhardmax:" << qhardmax.sizes() << std::endl;
        
        qhardmax_vec.push_back(qhardmax);
        realdataidxs_vec.push_back(pos_idx);   
        realqscores_vec.push_back(qscores);
        qlab_vec.push_back(qmaxindxs);
    }
    
    return qhardmax_vec;
}

void traintsformer(QJsonObject root)
{
    QJsonObject orgprms = root;
    
    int batch_idx = 0;
    float test_err_min = 100;

    int seed = -1;
    get_parameter_json(root, "seed", seed, true);
    if(seed>=0)
    {
        set_seed(seed);
    }        

    std::string modelbasename = root["modelname"].toString().toStdString();
    std::cout << "Output model name:" << modelbasename << std::endl;
    std::string backup_dir = "backup/" + modelbasename;
    std::string log_file = backup_dir + "/trainlog.txt";
    std::string best_model_file = backup_dir + "/best_model.pt";
    std::string lastest_model_file = backup_dir + "/latest_model.pt";
      

    int batchsize = 2200;
    get_parameter_json(root, "batchsize", batchsize, true);
    int accum_grad_steps = 1;
    get_parameter_json(root, "accum_grad", accum_grad_steps);
    float learning_rate = 0.01;
    get_parameter_json(root, "learning_rate", learning_rate, true);
    std::string Optim = "SGD";
    get_parameter_json(root, "optimizer", Optim, true);

    if(accum_grad_steps > 1)
    {
        batchsize /= accum_grad_steps;
        if(batchsize==0)
        {
            std::cout << "wrong value: accum_grad\n";
            return;
        }
    }
    
    int eval_interval = 1000;
    get_parameter_json(root, "eval_interval", eval_interval);

    std::string netmodel = "PreNorm_140_12";
    get_parameter_json(root, "netmodel", netmodel, true);
    
    std::shared_ptr<TSFormer> snet;

    std::string init_modelfile;
    get_parameter_json(root, "init_modelfile", init_modelfile);
    int start_iter = -1;
    get_parameter_json(root, "start_iter", start_iter);
    
    if(start_iter==-1)
    {
        if(init_modelfile.length()>0)
        {
            QJsonObject parms;
            snet = createTSFormer(netmodel, root);
            loadTSFormer(init_modelfile, snet, parms, false);
            std::cout << "model loaded from " << init_modelfile << std::endl;
        }
        else
        {
            snet = createTSFormer(netmodel, root);
        
            std::string pretrained_appmodel = "../vismetric/resnet50.pt";
            get_parameter_json(root, "pretrained_appmodel", pretrained_appmodel, true);
            snet->load_pretrained_app(pretrained_appmodel);
            //std::cout << *snet << std::endl;
            //exit(0);
        }
    }
    else if (start_iter<=-2)
    {
        if (start_iter==-2)
        {
            init_modelfile = lastest_model_file;
        }
        else if(start_iter==-3)
        {
            init_modelfile = best_model_file;
        }
        else if(init_modelfile.length()==0)
        {
            std::cout << "no initial model file provided\n";
            return;
        }
        
        QJsonObject parms;
        loadTSFormer(init_modelfile, snet, parms);
        netmodel = parms["netmodel"].toString().toStdString();               
        std::cout << "model loaded from " << init_modelfile << std::endl;
        
        batch_idx = parms["iter"].toInt();
        get_parameter_json(parms, "learning_rate", learning_rate, true);
        test_err_min = parms["err_min"].toDouble();

        root["use_appearance"] = parms["use_appearance"];
        root["use_motion"] = parms["use_motion"];
        root["use_size"] = parms["use_size"];
        root["basenetfile"] = parms["basenetfile"];
        root["appfeature"] = parms["appfeature"];
    }
        
    //set appearance features 
    set_appfeature(root);
    
    //read train and test sequences
    std::vector<SequenceInfo> trainsequences;
    read_sequences_from_json(root, "trainsequences", trainsequences);     

    std::vector<SequenceInfo> testsequences;
    read_sequences_from_json(root, "testsequences", testsequences);
    bool allow_timeconflict = true;            //for validation only
    
    //read training parameters
    int use_appearance = 0;
    get_parameter_json(root, "use_appearance", use_appearance, true);
    int use_motion = 0;
    get_parameter_json(root, "use_motion", use_motion, true);
    bool use_size = false;
    get_parameter_json(root, "use_size", use_size, true);
    
    float simulated_motion = 1;
    get_parameter_json(root, "simulated_motion", simulated_motion, true);    
    double timestep = 10;
    get_parameter_json(root, "timestep", timestep);
    double normimsize = 400;
    get_parameter_json(root, "normimsize", normimsize);  

    int multigpu = 1;
    get_parameter_json(root, "multigpu", multigpu);
    if(multigpu>0 && torch::cuda::device_count()>1)
    {
        std::cout << "Using " << torch::cuda::device_count() << " GPUs\n";
    }
    else
    {
        multigpu = 0;
    }

    snet->to(torch::kCUDA);

    std::string metric_learning_method = "Naive";
    get_parameter_json(root, "metric_learning", metric_learning_method, true);    

    //set simulation parameters
    TrackSetOptions opt;
    opt.simul = simulated_motion;
    opt.use_appearance = use_appearance;
    opt.use_motion = use_motion;
    opt.use_size = use_size;
    opt.timestep = timestep;
    opt.normimsize = normimsize;
    get_parameter_json(root, "p_static", opt.tssp.p_static);
    get_parameter_json(root, "numtargets", opt.maxntracks);
    get_parameter_json(root, "noise", opt.tssp.sx);              //simulation noise
    opt.tssp.sy = opt.tssp.sx;
    get_parameter_json(root, "smpl_noise", opt.smpl.dx);         //sampling noise for training video
    opt.smpl.dy = opt.smpl.dx;
    get_parameter_json(root, "maxocclength", opt.maxocclength);
    get_parameter_json(root, "vmax", opt.tssp.vxmax);
    opt.tssp.vymax = opt.tssp.vxmax;
    get_parameter_json(root, "amax", opt.tssp.axmax);
    opt.tssp.aymax = opt.tssp.axmax;
    get_parameter_json(root, "curvt_max", opt.tssp.curvt_max);
    get_parameter_json(root, "max_data_length", opt.max_data_length);
    get_parameter_json(root, "max_track_length", opt.max_track_length);
    get_parameter_json(root, "app_duplicate", opt.tssp.app_duplicate);
    get_parameter_json(root, "p_difclt", opt.tssp.p_difficult);
    get_parameter_json(root, "p_nonlinear", opt.tssp.p_nonlinear);
    get_parameter_json(root, "p_use_sensor", opt.tssp.p_use_sensor);
    get_parameter_json(root,"p_occ", opt.p_occ);
    get_parameter_json(root,"p_detect_fail", opt.p_detect_fail);
    get_parameter_json(root, "flipboxes", opt.smpl.flipboxes);
    get_parameter_json(root, "shiftboxes", opt.smpl.shiftboxes);
    opt.visdir = backup_dir;

    //parameters to be written into the output model file
    QJsonObject trainparms;
    trainparms["metric_learning_method"] = QString::fromStdString(metric_learning_method);
    trainparms["netmodel"] = QString::fromStdString(netmodel);
    trainparms["timestep"] = timestep;
    trainparms["normimsize"] = normimsize;
    trainparms["maxocclength"] = opt.maxocclength;
    trainparms["max_data_length"] = opt.max_data_length;
    trainparms["max_track_length"] = opt.max_track_length;
    trainparms["numtargets"] = opt.maxntracks;
    trainparms["appfeature"] = root["appfeature"];
    if(use_motion)
    {
        trainparms["simulated_motion"] = simulated_motion;
        trainparms["vmax"] = opt.tssp.vxmax;
        trainparms["amax"] = opt.tssp.axmax;
        trainparms["noise"] = opt.tssp.sx;
        trainparms["p_static"] = opt.tssp.p_static;
        trainparms["p_difclt"] = opt.tssp.p_difficult;
        trainparms["p_nonlinear"] = opt.tssp.p_nonlinear;
        trainparms["p_use_sensor"] = opt.tssp.p_use_sensor;
        trainparms["basenetfile"] = root["basenetfile"];
    }
    trainparms["model_specifics"] = root["model_specifics"];

    //training data
    if(opt.simul < 1 || opt.use_appearance)
    {
        //if using appearance
        parse_train_sequences(trainsequences);
        parse_train_sequences(testsequences);
    }
    TrackSet traindata(trainsequences, opt);

    auto train_set = traindata.map(torch::data::transforms::Stack<>());
    std::cout << "train set loaded\n";    

    auto train_loader = torch::data::make_data_loader<torch::data::samplers::StreamSampler>(std::move(train_set), batchsize);

    //validation data
    int ntest = 2000;
    QJsonObject evalparms = root["eval_options"].toObject();

    get_parameter_json(evalparms, "ntest", ntest);
    get_parameter_json(evalparms, "max_data_length", opt.max_data_length);
    opt.ignore_max_data_length = false;
    get_parameter_json(evalparms, "ignore_max_data_length", opt.ignore_max_data_length);
    float testnoise = 0.2;
    get_parameter_json(evalparms, "testnoise", testnoise);
    opt.tssp.sy = opt.tssp.sx = testnoise;
    opt.smpl.dy = opt.smpl.dx = 0;              //no sampling noise for test video
    get_parameter_json(evalparms, "simulated_motion", opt.simul);
    int evalbatchsize = batchsize;
    get_parameter_json(evalparms, "batchsize", evalbatchsize);
    bool testdata_on_disk = false;
    get_parameter_json(evalparms, "testdata_on_disk", testdata_on_disk);
    std::string testdata_dir = backup_dir + "/testbinary";    
    
    std::vector<std::vector<float>> xtest;
    std::vector<std::vector<float>> ytest;
    std::vector<std::string> testbinfiles;
    if(opt.simul == 1)
    {
        if(!opt.use_appearance)
        {
            simul_trackset(ntest, xtest, ytest, opt);
        }
        else
        {
            if(testsequences.empty())
            {
                simulapp_trackset(ntest, traindata.seqInfs, xtest, ytest, opt);
            }
            else
            {
                simulapp_trackset(ntest, testsequences, xtest, ytest, opt);
            }
        }        
    }
    else if(testdata_on_disk)
    {
        sample_trackset_from_vids_2files(ntest, testsequences, testdata_dir, "tsdat", testbinfiles, opt);
    }
    else   
    {
        sample_trackset_from_vids(ntest, testsequences, xtest, ytest, opt);
    }

    int maxiters = 1000000;
    get_parameter_json(root, "maxiterations", maxiters);

    //std::cout << "learning_rate:" << learning_rate << std::endl;    
    std::shared_ptr<torch::optim::Optimizer> optimizer = create_optimizer(snet, learning_rate, Optim);    

    int max_noimprovements = 15;
    get_parameter_json(root, "max_noimprovements", max_noimprovements);
    

    float avloss = -1;
    bool avlossinit = true;

    if(batch_idx==0)
    {
        QDir().mkpath(QString::fromStdString(backup_dir));
        
        save_json(orgprms, backup_dir + "/" + "params.json");

        std::ofstream flog(log_file, std::ofstream::out);
        flog << "netmodel:" << netmodel << std::endl;
        flog << "metric_learning_method:" << metric_learning_method << std::endl;
        flog << "modelbasename:" << modelbasename << std::endl;
        flog << "simulated_motion:" << simulated_motion << std::endl;
        flog << "use_appearance:" << use_appearance << std::endl;
        flog << "use_motion:" << use_motion << std::endl;
        if(use_appearance==1) flog << "appfeature:" << appFeatureType() << std::endl;
        flog << "learning_rate:" << learning_rate << std::endl;
        flog << "timestep:" << timestep << std::endl;
        if(normimsize !=400) flog << "normimsize:" << normimsize << std::endl;
        flog << "p_occ:" << opt.p_occ << std::endl;
        flog << "p_detect_fail:" << opt.p_detect_fail << std::endl;
        flog << "p_use_sensor:" << opt.tssp.p_use_sensor << std::endl;
        if(simulated_motion>0) flog << "p_difclt:" << opt.tssp.p_difficult << std::endl;  
        if(opt.tssp.p_nonlinear>0) flog << "p_nonlinear:" << opt.tssp.p_nonlinear << std::endl;  
        flog << "    iter       avloss           test error         iou           recall        precision            success\n";

        std::cout << "testing...\n";
        float test_err=0;
        float recall, precision, iou, edice, successrate;
        test_tsformer(snet, multigpu, batchsize, allow_timeconflict,
                      xtest, ytest, testbinfiles, test_err, recall, precision, iou, edice, successrate);
        std::cout << "test error = " << test_err << " iou=" << iou << " recall=" << recall << " precision=" << precision << " success=" << successrate << std::endl;

        flog << std::setw(10) << batch_idx << std::setw(15) << avloss << std::setw(15) << test_err
             << std::setw(15) << iou << std::setw(15) << recall << std::setw(15) << precision << std::setw(15) << successrate;
        flog << std::endl;

        test_err_min = test_err;

        flog.close();
    }


    if(seed>=0)
    {
        set_seed(seed + batch_idx);
    }

    QJsonObject train_states;
    std::string statefile = backup_dir + "/" + "states.json";
    train_states["eval_interval"] = eval_interval;
    train_states["learning_rate"] = learning_rate;
    train_states["max_noimprovements"] = max_noimprovements;
    train_states["reload_last_best"] = 0;
    save_json(train_states, statefile);

    
    //main training loop
    int noimprovements = 0;
    int nan_number = 0;   
    
    auto extra_loss_names = snet->extra_loss_names();

    for(int it=0; it <maxiters; it++)
    {
        //snet->train();

        int naccum = 0;
        float loss_accum = 0;
        float loss_ce_accum=0, loss_dice_accum=0;
        std::vector<float> loss_extra_accum(snet->num_extra_loss(), 0);
       
        clock_t t_old = clock();

        for(auto& batch : *train_loader)
        {
            snet->train();
            //std::cout << "set train mode\n";

            at::Tensor data = batch.data.to(torch::kCUDA);
            at::Tensor lab_full = batch.target.to(torch::kCUDA);
                                   
            std::string msg;
            auto loss_vec = snet->queryloss(data, lab_full, msg);
                        
            if(loss_vec.empty())
            {
                continue;
            }
            
            auto loss = loss_vec[0];
            auto loss_ce = loss_vec[1];
            auto loss_dice = loss_vec[2];
            
            loss /= accum_grad_steps;

            AT_ASSERT(!std::isnan(loss.template item<float>()));

            loss.backward();

            loss_accum += loss.item<float>();
            
            loss_ce_accum += loss_ce.template item<float>()/accum_grad_steps;
            loss_dice_accum += loss_dice.template item<float>()/accum_grad_steps;
            
            for(int i =0; i< snet->num_extra_loss(); i++)
            {
                loss_extra_accum[i] += loss_vec[3 + i].template item<float>()/accum_grad_steps;
            }
            
            //exit(0);

            if(++naccum==accum_grad_steps)
            {
                optimizer->step();

                if(avlossinit)
                {
                    avloss = loss_accum;
                    avlossinit = false;
                }
                else
                {
                    avloss = 0.1*loss_accum + 0.9*avloss;
                }
                
                std::stringstream ssextra;
                ssextra << "dice:" << std::setw(8) << std::setprecision(4) << loss_dice_accum
                    << " ce:" << std::setw(8) << std::setprecision(4) << loss_ce_accum;
                //ssextra << " emb:" << std::setprecision(4) << torch::cat(emb_loss_vec).mean().template item<float>();
                
                for(int i =0; i< snet->num_extra_loss(); i++)
                {
                    if(extra_loss_names[i].length()>0)
                    {
                        ssextra << " " << extra_loss_names[i] << ":" << std::setw(8) << std::setprecision(4) << loss_extra_accum[i];
                    }
                }
                
                std::cout << std::setw(10) << batch_idx << " Loss:" << std::setw(8) << std::setprecision(4) << std::fixed << loss_accum 
                    << " " << ssextra.str() << snet->train_info()
                    << " avLoss:" << std::setw(8) << std::setprecision(4) << std::fixed <<avloss << std::endl;

                //exit(0);

                //std::cout << "batch_idx=" << batch_idx << std::endl;
                //std::cout << "time per step: " << (clock() - t_old) / (double) CLOCKS_PER_SEC << std::endl;
                t_old = clock();

                if (batch_idx>0 && (batch_idx % eval_interval == 0) )
                {
                    std::cout << "testing...\n";
                    float test_err=0;
                    float recall, precision, iou, edice, successrate;                    
                    test_tsformer(snet, multigpu, batchsize, allow_timeconflict, 
                                  xtest, ytest, testbinfiles, test_err, recall, precision, iou, edice, successrate);
                    std::cout << "test error = " << test_err << " iou=" << iou << " recall=" << recall 
                        << " precision=" << precision << " success=" << successrate << std::endl;
                    
                    std::ofstream flog(log_file, std::ofstream::out | std::ofstream::app);
                    flog << std::setw(10) << batch_idx << std::setw(15) << avloss << std::setw(15) << test_err
                         << std::setw(15) << iou << std::setw(15) << recall << std::setw(15) << precision << std::setw(15) << successrate;


                    if(test_err < test_err_min)
                    {
                        test_err_min = test_err;
                        //torch::save(snet, ss.str());
                        saveTSFormer(best_model_file, snet, trainparms);

                        std::cout << "best model saved\n";
                        flog << "       best model saved";
                        noimprovements = 0;
                    }
                    else
                    {
                        noimprovements++;
                    }

                    //torch::save(snet, ss.str());
                    saveTSFormer(lastest_model_file, snet, trainparms);

                    if(noimprovements > max_noimprovements)
                    {
                        //torch::load(snet, backup_dir + "/" + "best_model.pt");
                        try
                        {
                            QJsonObject parms;
                            loadTSFormer(best_model_file, snet, parms, false);      //create_newmodel= false
                            snet->to(torch::kCUDA);
                            
                            batch_idx = parms["iter"].toInt();

                            std::cout << "reloaded previous best model\n";
                            flog << "    reloaded previous best model";
                        }
                        catch(...)
                        {
                            std::cout << "failed loading previous best model\n";
                            flog << "    failed loading previous best model";
                        }

                        //reduce learning rate
                        learning_rate *= 0.5;
                        if(learning_rate < 1e-10) exit(0);
                        noimprovements = 0;
                        
                        if(change_learning_rate(optimizer, learning_rate, Optim))
                        {
                            train_states["learning_rate"] = learning_rate;
                            save_json(train_states, statefile);
                            std::cout << "changed learning rate=" << learning_rate << std::endl;
                            flog << "   changed LR=" << learning_rate ;
                        }                        
                    }

                    load_json(statefile, train_states);
                    if(train_states["eval_interval"] != eval_interval)
                    {
                        eval_interval = train_states["eval_interval"].toInt();
                        std::cout << "changed eval_interval=" << eval_interval << std::endl;
                    }
                    if(train_states["max_noimprovements"] != max_noimprovements)
                    {
                        max_noimprovements = train_states["max_noimprovements"].toInt();
                        std::cout << "changed max_noimprovements=" << max_noimprovements << std::endl;
                    }

                    if(train_states["reload_last_best"] != 0)
                    {
                        train_states["reload_last_best"] = 0;

                        //torch::load(snet, backup_dir + "/" + "best_model.pt");
                        QJsonObject parms;
                        loadTSFormer(best_model_file, snet, parms);
                        snet->to(torch::kCUDA);

                        std::cout << "reloaded previous best model\n";
                        flog << "    reloaded previous best model";

                        save_json(train_states, statefile);
                    }

                    if(fabs(train_states["learning_rate"].toDouble() - learning_rate) > 1e-10)
                    {
                        learning_rate = train_states["learning_rate"].toDouble();
                        if(change_learning_rate(optimizer, learning_rate, Optim))
                        {
                            std::cout << "changed learning rate=" << learning_rate << std::endl;
                            flog << "   changed LR=" << learning_rate ;
                        }                        
                    }

                    flog << std::endl;
                    flog.close();
                }

                batch_idx++;
                trainparms["iter"] = batch_idx;
                trainparms["learning_rate"] = learning_rate;
                trainparms["err_min"] = test_err_min;
                trainparms["noimprovements"] = noimprovements;

                optimizer->zero_grad();
                naccum = 0;
                loss_accum = 0;     
                loss_ce_accum=loss_dice_accum=0;
                for(int i =0; i< snet->num_extra_loss(); i++)
                {
                    loss_extra_accum[i] = 0;
                }
            }
        }
    }
}

cv::Mat draw_track_retrieved(std::vector<std::vector<int>> query_member_idx, std::vector<float>& xin, const int indim,
                            double normimsize, std::string track3dfile="track3d.txt")
{
    int kk = query_member_idx.size();

    //std::cout << "clusters:\n";
    cv::Mat outim = cv::Mat::zeros(1200, 1200, CV_8UC3);

    std::ofstream f3d;
    
    if(track3dfile.length()>0) 
    {
        f3d = std::ofstream(track3dfile, std::ofstream::out);
    }

    for(int c=kk-1; c >=0; c--)
    {
        int R,G,B;
        if(c==kk-1)
        {
            R = G = B = 128  ;
        }
        else
        {
            getcolorcode64(c, R, G, B);
        }
        //std::cout << "cluster " << c << ": ";

        cv::Point p_old;
        int i_old;
        for(int j=0; j< query_member_idx[c].size(); j++ )
        {
            int i = query_member_idx[c][query_member_idx[c].size() - 1 -j];

            float t = xin[i*indim];
            float x = normimsize + xin[i*indim+1];
            float y = normimsize + xin[i*indim+2];

            if(f3d)
            {
                f3d << t << " " << x  << " " << y  << " " << B << " " << G << " " << R << " " << c << std::endl;
            }

            cv::Point p = cv::Point(x*400.0/normimsize, y*400.0/normimsize);            
            cv::circle(outim, p, 5, cv::Scalar(R,G,B), (c < kk-1) ? -1 : 1);

            //std::cout << "x=" << x << " y=" << y << " t=" << t << std::endl;

            //std::cout << "(" << t << ", " << x - normimsize << ", " << y - normimsize << "," << out_access[i][0] << "," << out_access[i][1] << ") ";
            //std::cout << "(" << t << ", " << x - normimsize << ", " << y - normimsize << ") ";

            if(j !=0 )
            {
                if (c < kk-1) cv::line(outim, p_old, p, cv::Scalar(R,G,B));
                //std::cout << "(" << t << ", " << x - normimsize << "," << y - normimsize << ", " << dys.at<double>(mapx_inv[i], mapx_inv[i_old])  << ") ";
            }
            else
            {
                //std::cout << "(" << t << ", " << x - normimsize << ", " << y - normimsize << ") ";
                double fontScale = 1;
                std::stringstream ss;
                ss << c ;
                cv::putText(outim,ss.str(),cv::Point(p.x, p.y-8),cv::FONT_HERSHEY_PLAIN,fontScale,cv::Scalar(R,G,B), 1);
            }
            p_old = p;
            i_old = i;
        }

        //std::cout << std::endl;
    }

    if(f3d)
    {
        f3d.close();
    }

    return outim;
}


void visualize_track_retrieved(std::vector<float>& xin, const int indim,  std::vector<int> i2c_map, std::vector<int> qidxs,
                               std::vector<float>& labin, double timestep, double normimsize,
                                 std::string retrievalimfile, std::string gtimfile, std::string plot3dfile)
{
    int nq = qidxs.size();
    std::vector<std::vector<int>> query_member_idx(nq+1);


    float tmin = 1000000000;
    float tmax=-tmin;
   
    int nx = xin.size()/indim;
    for (int i=0; i<nx; i++)
    {        
        int c = i2c_map[i];
        
        float t = xin[i*indim];

        if(t < tmin)
        {
            tmin = t;
        }

        if(t > tmax)
        {
            tmax = t;
        }
        
        query_member_idx[c].push_back(i);       //cv::Point2f(out_access[i][0], out_access[i][1]);
    }
    

    //sorting members in a cluster by time
    for(int c=0; c < nq; c++)
    {
        std::sort(query_member_idx[c].begin(), query_member_idx[c].end(),
                  [&xin, &indim](size_t i1, size_t i2) {return xin[i1*indim] < xin[i2*indim];});
    }
    
    cv::Mat outim = draw_track_retrieved(query_member_idx, xin, indim, normimsize, plot3dfile);
    cv::imwrite(retrievalimfile, outim);    
  
    if(labin.size()>0)
    {                
        std::set<int> gtlabs;
        std::map<int,int> gtc2idx;
        for (int i=0; i<nq; i++)
        {
            gtlabs.insert(labin[qidxs[i]]);
            gtc2idx[labin[qidxs[i]]] = i;
        }
        std::vector<std::vector<int>> gt_member_idx(nq+1);

        int n = xin.size()/indim;
        for (int i=0; i<n; i++)
        {
            int c = labin[i];
            if(gtlabs.find(c) != gtlabs.end())
            {
                int ci = gtc2idx[c];
                gt_member_idx[ci].push_back(i);       //cv::Point2f(out_access[i][0], out_access[i][1]);
            }
            else
            {
                gt_member_idx[nq].push_back(i); 
            }
        }

        for(int c=0; c < nq; c++)
        {
            std::sort(gt_member_idx[c].begin(), gt_member_idx[c].end(),
                      [&xin, &indim](size_t i1, size_t i2) {return xin[i1*indim] < xin[i2*indim];});
        }
        
        cv::Mat gtim = draw_track_retrieved(gt_member_idx, xin, indim, normimsize, "");

        cv::imwrite(gtimfile, gtim);       
    }

}

void visualize_track_retrieved_on_im(std::vector<float>& xin, const int indim, std::vector<std::vector<float>>& truthpos, 
                                    std::vector<int> mapx, std::vector<int> i2c_map, int nq,
                                    std::map<int, cv::Mat> t2im, double timestep, double normimsize, std::string outdir)
{
    QDir().mkpath(QString::fromStdString(outdir));
    
    std::map<int, std::vector<std::vector<float>>> objs;
    std::map<int, TTrack> trks;
    
    for (int k=0; k<mapx.size(); k++)
    {
        int i = mapx[k];

        int c = i2c_map[k];
        
        int f = truthpos[i][0];                       
        
        std::vector<float> objprms(6);
        objprms[0] = f;
        objprms[1] = c;
        objprms[2] = truthpos[i][1];
        objprms[3] = truthpos[i][2];
        objprms[4] = truthpos[i][3];
        objprms[5] = truthpos[i][4];
        
        //std::cout << t << " " << c << " " << xc << " " << yc << std::endl;
        
        if (objs.find(f) == objs.end())
        {
            objs[f] = std::vector<std::vector<float>>();
        }
        
        objs[f].push_back(objprms);
    }
       
    TrackVisualizer tvis;
    tvis.colorcnt = 64;
    
    for(auto &t: t2im)
    {
        int f = t.first;
        cv::Mat im = t.second;                
        
        for(auto& v: objs[f])
        {
            int c = v[1];                                    
            
            if (trks.find(c) == trks.end())
            {
                TTrack tck;
                tck.dt->ID = c;
                trks[c] = tck;
            }
            
            TPosition pp;
            pp.xmin() = v[2];
            pp.ymin() = v[3];
            pp.xmax() = v[4];            
            pp.ymax() = v[5];
            trks[c].addposition(pp);
            
            if (c<nq)
            {
                tvis.drawtrack(trks[c], im);
            }
            else
            {
                tvis.drawtrack(trks[c], im, false, true);
            }
        }
        std::stringstream outfile;
        outfile << outdir << "/" << "f" << std::setfill('0') << std::setw(5) << int(f) << ".jpg";
        std::cout << outfile.str() << "\r" << std::flush;
        cv::imwrite(outfile.str(), im);
    }
    std::cout << std::endl;
}

void validatetsformer(QJsonObject root, int seed)
{
    std::string modelfilename = root["modelname"].toString().toStdString();
    int ntest = 2000;
    get_parameter_json(root, "numtestsamples", ntest);
    
    double timestep = 10;
    double normimsize = 400;

    int batchsize = ntest;
    get_parameter_json(root, "batchsize", batchsize);
    
    int simulated_motion = 1;
    get_parameter_json(root, "simulated_motion", simulated_motion);    
    std::string outdir = ".";
    get_parameter_json(root, "outdir", outdir);
    
    //load the model file
    std::shared_ptr<TSFormer> snet;
    //torch::load(snet, modelfilename);
    QJsonObject parms;
    loadTSFormer(modelfilename, snet, parms);   
    
    set_appfeature(parms);
    int use_appearance = 0;
    get_parameter_json(parms, "use_appearance", use_appearance);
    int use_motion = 0;
    get_parameter_json(parms, "use_motion", use_motion);
    bool use_size = false;
    get_parameter_json(parms, "use_size", use_size);
    bool allow_timeconflict = true;
    get_parameter_json(root, "allow_timeconflict", allow_timeconflict);  
    
    std::string netmodel = parms["netmodel"].toString().toStdString();    
    if(parms.contains("timestep"))
    {
        timestep = parms["timestep"].toDouble();
    }
    if(parms.contains("normimsize"))
    {
        normimsize = parms["normimsize"].toDouble();
    }
    std::cout << "model loaded from " << modelfilename << std::endl;
    snet->eval();
    std::cout << "netmodel:" << netmodel << std::endl;    
    std::cout << "timestep=" << timestep <<std::endl;
    std::cout << "normimsize=" << normimsize <<std::endl;    
    const int indim = snet->input_dim();
    
    int multigpu = 1;
    get_parameter_json(root, "multigpu", multigpu);
    if(multigpu>0 && torch::cuda::device_count()>1)
    {
        std::cout << "Using " << torch::cuda::device_count() << " GPUs\n";
    }
    else
    {
        multigpu = 0;
    }

    //read simulation options
    if(seed>=0) set_seed(seed);

    TrackSetOptions opt;
    opt.simul = simulated_motion;
    opt.use_appearance = use_appearance;
    opt.use_motion = use_motion;
    opt.use_size = use_size;
    opt.timestep = timestep;   
    opt.normimsize = normimsize;
    get_parameter_json(root, "noise", opt.tssp.sx);
    opt.tssp.sy = opt.tssp.sx;
    get_parameter_json(root, "p_static", opt.tssp.p_static);
    get_parameter_json(root, "numtargets", opt.maxntracks);
    get_parameter_json(root, "maxocclength", opt.maxocclength);
    get_parameter_json(root, "max_track_length", opt.max_track_length);
    get_parameter_json(root, "max_data_length", opt.max_data_length);
    get_parameter_json(root, "vmax", opt.tssp.vxmax);
    opt.tssp.vymax = opt.tssp.vxmax;
    get_parameter_json(root, "amax", opt.tssp.axmax);
    opt.tssp.aymax = opt.tssp.axmax;
    get_parameter_json(root, "curvt_max", opt.tssp.curvt_max);
    get_parameter_json(root, "p_difclt", opt.tssp.p_difficult);
    get_parameter_json(root, "p_nonlinear", opt.tssp.p_nonlinear);
    get_parameter_json(root,"p_occ", opt.p_occ);
    get_parameter_json(root,"p_detect_fail", opt.p_detect_fail);
    get_parameter_json(root, "flipboxes", opt.smpl.flipboxes);
    get_parameter_json(root, "shiftboxes", opt.smpl.shiftboxes);
    opt.ignore_max_data_length = true;
    
    //obtain recorded data in textfiles
    std::string datafile;
    get_parameter_json(root, "datafile", datafile);

    std::vector<std::string> datafiles;

    if(datafile.length() > 0)
    {
        datafiles.push_back(datafile);
    }
    else
    {
        if(!root["datafiles"].isNull())
        {
            QJsonArray qarr = root["datafiles"].toArray();

            foreach (const QJsonValue & f, qarr)
            {
                std::string fname = f.toString().toStdString();
                datafiles.push_back(fname);
            }
        }
    }

    std::vector<std::vector<float>> xins;
    std::vector<std::vector<int>> labins;
    std::vector<std::string> outputnames;
    std::vector<std::map<int, cv::Mat>> imgins;
    std::vector<std::string> trackres_dirs;    
    std::vector<std::vector<std::vector<float>>> xbox;
    
    if(datafiles.size()>0)
    {
        //if text data are given
        std::cout << "reading datafiles:\n";                                
        
        int nskip = 1;
        get_parameter_json(root, "nskip", nskip);

        for(auto &fname : datafiles)
        {
            std::vector<float> xin;
            std::ifstream fx(fname, std::ifstream::in);

            if(fx.is_open())
            {
                while (! fx.eof())
                {
                    float t, x, y;
                    fx >> t;                                                                
                    fx >> x;
                    fx >> y;
                    
                    if (timestep != 10) t *= timestep/10.0;
                    if (normimsize != 400)
                    {
                        x *= normimsize/400;
                        y *= normimsize/400;
                    }
                    
                    if(fx.good())
                    {
                        xin.push_back(t);
                        xin.push_back(x);
                        xin.push_back(y);
                    }
                }

                if(nskip>1)
                {
                    std::set<float> tmset;
                    int nx = xin.size()/indim;
                    for(int i=0 ; i< nx; i++)
                    {
                        float t = xin[indim*i];
                        if(tmset.find(t) == tmset.end())
                        {
                            tmset.insert(t);
                        }
                    }
                    //temporal downscaling
                    std::set<float> tmtmp;
                    int cnt = 0;
                    for(auto& t : tmset)
                    {
                        if((cnt++ % nskip == 0))
                        {
                            tmtmp.insert(t);
                        }
                    }
                    std::vector<float> xtmp;
                    for(int i=0 ; i< nx; i++)
                    {
                        float t = xin[indim*i];
                        if(tmtmp.find(t) != tmtmp.end())
                        {
                            for(int j=0; j< indim; j++) xtmp.push_back(xin[indim*i + j]);                            
                        }

                    }
                    xin = xtmp;
                }
                std::cout <<fname << ":" << xin.size() << " elemenst read\n";
                fx.close();
            }
            xins.push_back(xin);
            labins.push_back(std::vector<int>());//no groundtruth
            
            QFileInfo qc(QString::fromStdString(fname));
            outputnames.push_back(qc.baseName().toStdString());
        }
    }
    else if(!root["snapshots"].isNull())
    {
        std::cout << "reading video snapshots:\n";
        //if video snapshots are given
        TrackSetOptions copt = opt;
        copt.smpl.flipboxes = false;
        copt.smpl.shiftboxes = false;
        copt.ignore_max_data_length = true;
        QJsonArray dataarrays = root["snapshots"].toArray();
        foreach (const QJsonValue & f, dataarrays)
        {
            QJsonObject qo = f.toObject();
            
            std::vector<VideoSnapInfo> vsn;
            std::shared_ptr<SequenceInfo> seqinf = read_vidsnap_from_json(qo, vsn);

            QFileInfo qc(QString::fromStdString(seqinf->imagefolder));
            
            parse_train_sequence(*seqinf);
            std::cout << seqinf->frameinfo.size() << " frames "
                  << seqinf->track_from_id.size() << " trackIDs "
                  << seqinf->detectcount << " detections" <<std::endl << std::endl;
            
            std::string track_res = "";
            get_parameter_json(qo, "track_res", track_res); 
            
            int nmax_reached = 0, nwinsize_reduction = 0;
            std::cout << "start_f=";            
            for(auto & vs : vsn)
            {                
                std::vector<float> d_vec,  r_lab_track;
                std::string scene_note;
                if(sample_part_of_vid(*seqinf, vs.startframe, copt, d_vec, r_lab_track, scene_note, nmax_reached, nwinsize_reduction))
                {                                        
                    std::vector<int> labin;
                    int nx = r_lab_track.size()/YLABDIM;
                    for(int i=0; i< nx; i++)
                    {
                        int y = r_lab_track[YLABDIM*i];
                        labin.push_back(y);
                    }
                    
                    xins.push_back(d_vec);                    
                    labins.push_back(labin);
                    
                    std::stringstream ss;
                    ss << qc.baseName().toStdString() << "_" << vs.startframe;
                    outputnames.push_back(ss.str());
                    
                    std::cout << vs.startframe << " " << std::endl;   
                    
                    if(nwinsize_reduction > 0)
                    {
                        std::cout << "window size reduced " << nwinsize_reduction << " times\n";
                    }
                    
                    std::map<int, cv::Mat> t2im;
                    std::map<std::pair<int, int>, TPosition>  fc2pos;
                    std::vector<std::vector<float>> truthpos;
                    
                    if(track_res.size()>0)
                    {
                        //read images for track visualization                        
                        for(int f= vs.startframe; f < vs.startframe + opt.max_track_length && f <seqinf->frameinfo.size(); f++)
                        {
                            //std::cout << seqinf->frameinfo[f].time << " " << seqinf->frameinfo[f].imfile << std::endl;
                            cv::Mat im = cv::imread(seqinf->frameinfo[f].imfile);
                            
                            t2im[f] = im;
                            
                            for(auto &trpnt : seqinf->frameinfo[f].tps)
                            {
                                TPosition pos = trpnt.ptr->clone();
                                fc2pos[std::pair<int,int>(f, pos.trackID())] = pos;
                            }
                        }                 
                        
                        for(int i=0; i< nx; i++)
                        {
                            double tme = d_vec[i*indim];
                            int f = (int)(0.5 + tme/timestep) + vs.startframe; 
                            int c = labin[i];                            
                                
                            if(fc2pos.find(std::pair<int,int>(f, c)) == fc2pos.end() )
                            {
                                std::cout << "error:" << " f=" << f << " c=" << c << " not found " << " tme=" << tme << " i=" << i << "\n";
                            }
                            
                            TPosition pos = fc2pos[std::pair<int,int>(f, c)];                                                                                                                                            
                            
                            std::vector<float> fp(5);
                            fp[0] = f;
                            fp[1] = pos.xmin();
                            fp[2] = pos.ymin();
                            fp[3] = pos.xmax();
                            fp[4] = pos.ymax();
                            
                            truthpos.push_back(fp);
                                                        
                            //std::cout << "t=" << tme << " c=" << c << " f=" << f << " xc=" <<  xc << " yc=" << yc << std::endl;
                        }
                    }
                    imgins.push_back(t2im);                      
                    trackres_dirs.push_back(track_res);
                    xbox.push_back(truthpos);
                }
            }
            std::cout << std::endl;
        }
    }
    else
    {
        //if no data example is given, perform evaluation on the propvided test sequences
        
        //read the test sequences
        std::vector<SequenceInfo> testsequences;
        read_sequences_from_json(root, "testsequences", testsequences);  
        
        std::cout << "testing:\n";
        std::vector<std::vector<float>> xtest;
        std::vector<std::vector<float>> ytest_full;
        std::vector<std::string> testbinfiles;

        if(opt.simul)
        {
            if(opt.use_appearance)
            {
                //if using appearance
                parse_train_sequences(testsequences);
                simulapp_trackset(ntest, testsequences, xtest, ytest_full, opt);
            }
            else
            {
                simul_trackset(ntest, xtest, ytest_full, opt);
            }
        }
        else
        {
            std::cout << "sampling from real videos\n";
            parse_train_sequences(testsequences);
            sample_trackset_from_vids(ntest, testsequences, xtest, ytest_full, opt);
        }
        
        std::cout << "testing...\n";
        float test_err=0;
        float recall, precision, iou, edice, successrate;
        test_tsformer(snet, multigpu, batchsize, allow_timeconflict,
                      xtest, ytest_full,   testbinfiles, test_err, recall, precision, iou, edice, successrate);
        std::cout << "test error = " << test_err << " iou=" << iou << " recall=" << recall << " precision=" 
            << precision << " success=" << successrate << std::endl;
    }
    
    for(int q=0; q < xins.size(); q++)
    {        
        std::string retrievalimfile, gtimfile, p3dfile="track3d.txt";
        if(datafile.length()>0)
        {
            retrievalimfile = "retrieved.png";
        }        
        else
        {
            retrievalimfile = outdir + "/clusters_" + outputnames[q] + ".png";
            gtimfile = outdir + "/groundtruth_" + outputnames[q] + ".png";
            p3dfile = outdir + "/p3d_" + outputnames[q] + ".txt";            
        }        
        
        std::vector<int> mapx;        
        for (int i=0; i<xins[q].size()/indim; i++)
        {
            //collect the valid entries where the time stamp >=0            
            if(xins[q][indim*i] >=0 ) mapx.push_back(i);
        }
        
        const int nx = mapx.size();
        
        //create the current data input
        std::vector<float> x_current;        
        for(int i=0; i< nx; i++) 
        {
            for(int j=0; j < indim; j++)  x_current.push_back(xins[q][indim*mapx[i] + j]);              
        }
                        
        auto ts = torch::from_blob(x_current.data(),{1,x_current.size()}, torch::kFloat).clone();
        ts = ts.unsqueeze(0).cuda();
        
        //groundtruth labels if available
        std::vector<float> y_current;
        at::Tensor tlab;
        if(labins[q].size()>0)
        {
            for(int i=0; i< nx; i++) 
            {
                y_current.push_back(labins[q][mapx[i]]);
            }
            tlab = torch::from_blob(y_current.data(),{y_current.size(), 1}, torch::kFloat).clone();
        }
        
        //calling model
        std::vector<at::Tensor> qassigmap_vec, quidxs_vec, realdataidxs_vec, realqscores_vec, qlab_vec;
        if (allow_timeconflict)
        {
            qassigmap_vec = snet->lastframe_query(ts, quidxs_vec, realdataidxs_vec, realqscores_vec, qlab_vec);
        }
        else
        {
            qassigmap_vec = snet->lastframe_query_notimeconflict(ts, quidxs_vec, realdataidxs_vec, realqscores_vec, qlab_vec);  
            //qassigmap_vec = snet->lastframe_query_multistage(ts, quidxs_vec, realdataidxs_vec, realqscores_vec, qlab_vec);
        }        

        //std::cout << "quidxs:\n" << quidxs_vec[0] << std::endl;
        int nq = quidxs_vec[0].numel();
        
        if(nq==0) continue;                
        
        std::vector<int> i2c_map_final(nx);
        for (int i=0; i< nx; i++)
        {
            int c = qlab_vec[0][i].template item<float>(); 
            i2c_map_final[i] = c;
        }
        
        std::vector<int> qidxs(nq);
        for (int i=0; i< nq; i++)
        {
            qidxs[i] = quidxs_vec[0][i].template item<float>();
        }
        //std::cout << "qidxs:\n" << qidxs << std::endl;
        
        if(y_current.size()>0)
        {            
            std::map<int,int> y2q;
            std::vector<int> nrec(nq,0), nprc(nq,0);
            std::vector<double> ncorrects(nq,0);
            for (int i=0; i< nq; i++)
            {
                y2q[(int)y_current[qidxs[i]]] = i;
                //std::cout << x_current[indim*qidxs[i]] << ":" << y_current[qidxs[i]] << "->" << i2c_map_final[qidxs[i]] << std::endl;
            }
            //evaluate performance
            for (int i=0; i< nx; i++)
            {
                int c = i2c_map_final[i];
                
                if(c<nq)
                {
                    nprc[c]++;
                }
                
                int yt = y_current[i];
                
                if(y2q.find(yt) != y2q.end())
                {
                    //yt belongs to one last frame query
                    int ct = y2q[yt];
                    
                    nrec[ct]++;
                    
                    if(c==ct)
                    {
                        ncorrects[ct] += 1;
                    }
                }                                
            }
            
            float rc=0, prec=0;
            for (int i=0; i< nq; i++)
            {
                rc += ncorrects[i]/nrec[i];
                prec += nprc[i]==0 ? 1 :(ncorrects[i]/nprc[i]);
            }
            rc /= nq;
            prec /= nq;
            
            std::cout << "recall=" << rc << " precision=" << prec << std::endl;
        }
        
        visualize_track_retrieved(x_current, indim, i2c_map_final, qidxs, y_current, timestep, normimsize,
                                 retrievalimfile, gtimfile, p3dfile);
        
        if(!root["snapshots"].isNull() && trackres_dirs[q].size()>0)
        {            
            visualize_track_retrieved_on_im(xins[q], indim, xbox[q], mapx, i2c_map_final, nq,
                                    imgins[q], timestep, normimsize, outdir + "/" + trackres_dirs[q]);
        }
        
    }
}


std::vector<at::Tensor> TSCluster::extra_loss(int u, at::Tensor data, at::Tensor embeds, at::Tensor lab_s, 
                                         at::Tensor pos_idx, at::Tensor q_idx)
{
    //std::cout << "embeds:" << embeds.sizes() << std::endl;
    std::vector<at::Tensor> extr_losses;
    
    int n = pos_idx.numel();
    
    auto embeds_s = embeds.slice(1, u, u+1).squeeze(1);                
    embeds_s = embeds_s.index(pos_idx);
    //auto emb_dist = 2*torch::sigmoid(torch::cdist(embeds_s, embeds_s)) - 1;  //pair-wise distances                

    auto labrep = lab_s.index(pos_idx).repeat({1, n});
    //std::cout << "labrep:" << labrep.sizes() << std::endl;
    //auto lab_diff = (labrep != (labrep.t()));
    //std::cout << "labdiff\n=" << lab_diff << std::endl;

    //auto emb_err = torch::mse_loss(emb_dist, lab_diff.to(torch::kFloat));
    //emb_loss_vec.push_back(emb_err.view({1}));

    auto emb_dist = torch::cdist(embeds_s, embeds_s);
    const float marg = 1;
    auto emb_err = torch::where(labrep != (labrep.t()), torch::relu(disthr + 0.5*marg - emb_dist), torch::relu(emb_dist - disthr + 0.5*marg));
    //std::cout << "emb_err:" << emb_err.sizes() << std::endl;
    auto emb_loss = emb_err.mean() + torch::relu(0.5*marg - disthr);
    //std::cout << "emb_loss:" << emb_loss << std::endl;
    
    extr_losses.push_back(3*emb_loss);
    
    return extr_losses;
}

std::vector<at::Tensor> TSClusterB::extra_loss(int u, at::Tensor data, at::Tensor embeds, at::Tensor lab_s, 
                                         at::Tensor pos_idx, at::Tensor q_idx)
{
    //std::cout << "embeds:" << embeds.sizes() << std::endl;
    std::vector<at::Tensor> extr_losses;
    
    int n = pos_idx.numel();
    
    auto embeds_s = embeds.slice(1, u, u+1).squeeze(1);                
    embeds_s = embeds_s.index(pos_idx);
    //auto emb_dist = 2*torch::sigmoid(torch::cdist(embeds_s, embeds_s)) - 1;  //pair-wise distances                

    auto labrep = lab_s.index(pos_idx).repeat({1, n});    

    auto emb_dist = torch::cdist(embeds_s, embeds_s);
    const float marg = 1;
    auto emb_err = torch::where(labrep != (labrep.t()), torch::relu(disthr + 0.5*marg - emb_dist), torch::relu(emb_dist - disthr + 0.5*marg));
    //std::cout << "emb_err:" << emb_err.sizes() << std::endl;
    auto emb_loss = emb_err.mean() + torch::relu(0.5*marg - disthr);
    //std::cout << "emb_loss:" << emb_loss << std::endl;
    
    extr_losses.push_back(3*emb_loss);
    
    return extr_losses;
}

std::vector<at::Tensor> TSFormerC::extra_loss(int u, at::Tensor data, at::Tensor embeds, at::Tensor lab_s, 
                                         at::Tensor pos_idx, at::Tensor q_idx)
{
    //std::cout << "embeds:" << embeds.sizes() << std::endl;
    std::vector<at::Tensor> extr_losses;
    
    int n = pos_idx.numel();
    
    //reconstruction error        
    auto emb_s = embeds.slice(1,u, u+1).squeeze(1);        
    emb_s = emb_s.index(pos_idx);
    //std::cout << "em_s size " << emb_s.sizes()  << std::endl;

    auto data_s = data.slice(0, u, u+1).squeeze(0).view({-1, indim});        
    data_s = data_s.index(pos_idx);
    //std::cout << "data_s size " << data_s.sizes()  << std::endl;

    auto tm_s = data_s.slice(1,0,1);
    auto xy_s = 100*data_s.slice(1,1,3);
    //std::cout << "tm_s size " << tm_s.sizes()  << std::endl;
    auto tm_ext = tm_s.unsqueeze(0).expand({n, n, 1});
    auto emb_ext = emb_s.unsqueeze(1).expand({n, n, d_model});
    auto dec = decode(tm_ext, emb_ext, {}, {} );
    //std::cout << "dec:" << dec.sizes() << std::endl;

    auto xy_ext = xy_s.unsqueeze(0).expand({n, n, 2});
    //std::cout << "xy_ext size " << xy_ext.sizes()  << std::endl;

    auto labrep = lab_s.index(pos_idx).repeat({1, n});
    //std::cout << "labrep:" << labrep.sizes() << std::endl;
    auto lab_same = (labrep == (labrep.t()));
    auto lab_same_sum = lab_same.to(torch::kFloat).sum();
    //std::cout << "lab_same_sum:" << lab_same_sum << std::endl;
    
    auto residuals = torch::norm(dec - xy_ext,2, {2});

    auto xyerr = torch::where(lab_same, residuals, torch::relu(2*disthr - residuals) );
    xyerr = xyerr.mean() + torch::relu(10. - disthr);
    //std::cout << "xyerr=" << xyerr << std::endl;
        
    extr_losses.push_back(3*xyerr);
    
    return extr_losses;
}

///////////////////////////////////////

std::vector<at::Tensor> TSFormer::lastframe_query_multistage(at::Tensor data, 
                                                   std::vector<at::Tensor>& quidxs_vec, std::vector<at::Tensor>& realdataidxs_vec,
                                                     std::vector<at::Tensor>& realqscores_vec, std::vector<at::Tensor>& qlab_vec)
{
    std::vector<at::Tensor> qhardmax_vec;    
    realdataidxs_vec.clear();
    realqscores_vec.clear();
    qlab_vec.clear();
    
    torch::Tensor out_mask, qmask;    
    torch::Tensor embeds, decs;
    //auto qscores_vec = forward_mask(data, out_mask, embeds, quidxs_vec, qmask, decs, 1);   //last frame queries
    
    //pass all objects through the encode to get their embeddings
    embeds = encode(data, out_mask);                                      //nmax x nb x d_model
        
    //get embeddings of the last frame query objects         
    int nidxmax;        
    quidxs_vec.clear();
    std::vector<torch::Tensor> ftms;                
    getframe_objidx(data, input_dim(), quidxs_vec, ftms, nidxmax, 1);       //generate query object indexes          
    
    int m = out_mask.size(0);
    
    std::vector<at::Tensor> tm_vec;    
    std::vector<std::vector<int>> outofqueue_vec;
    std::vector<int> outofqueue_cnt(m), ns_vec;
    std::vector<std::vector<int64_t> > c_vec;
    std::vector<int> nc_vec;
    std::vector<std::map<float, std::vector<int>>> time2samples_vec(m);
    std::vector<at::Tensor> tquidxs_vec(m);
    for(int i=0; i< m; i++)
    {   
        //i-th track set                     
        auto non_neg_s = 1 - out_mask[i].view({-1,1}).to(torch::kFloat);
        auto pos_idx = torch::nonzero_numpy(non_neg_s)[0];            //get the indexes of valid data samples     
        
        //extract time stamps
        auto data_s = data.slice(0, i, i+1).squeeze(0).view({-1,input_dim()});
        auto tm_s =  data_s.slice(1,0,1).index(pos_idx).view({-1});    
        //std::cout << "tm_s:" << tm_s.sizes() << std::endl;
        
        realdataidxs_vec.push_back(pos_idx); 
        tm_vec.push_back(tm_s);
        
        int ns = pos_idx.numel();                             //number of valid samples
        ns_vec.push_back(ns);
        std::vector<int> outofqueue(ns, 0);
        outofqueue_vec.push_back(outofqueue);
        
        std::vector<int64_t> clabs(ns, -1);
        c_vec.push_back(clabs);
        
        for (int u=0; u<ns; u++)
        {
            float timestmp = tm_s[u].item<float>();
            time2samples_vec[i][timestmp].push_back(u);
        }
        
        int nc = quidxs_vec[i].numel(); 
        nc_vec.push_back(nc);
        tquidxs_vec[i] = quidxs_vec[i];
        
        for(int v=0; v<nc; v++)
        {
            int qidx = quidxs_vec[i][v].item<float>();
            outofqueue_vec[i][qidx] = 1;
            c_vec[i][qidx] = v;
        }
        outofqueue_cnt[i] = nc;
    }
        
    const int nsassigned_max = 200;
    bool all_done = false;
    
    for(int sl =0; !all_done; sl++)
    {        
        all_done = true;        
        //get decodings for query objects        
        auto qscores_vec = querryscore_byindex(data, embeds, out_mask, tquidxs_vec, qmask, decs );        
        
        for(int i=0; i< m; i++)
        {               
            //std::cout << "qscores.size=" << qscores_vec[i].sizes() << std::endl;
            int ns = ns_vec[i];            
            //std::cout << "ns=" << ns << " out of queue:" << outofqueue_cnt[i] << std::endl;
            
            if (outofqueue_cnt[i]>=ns)
            {
                continue;                     //this tracks et processed completely
            }
            
            //i-th track set                            
            auto pos_idx = realdataidxs_vec[i];            //get the indexes of valid data samples     

            //extract time stamps        
            auto tm_s =  tm_vec[i];    
            //std::cout << "tm_s:" << tm_s.sizes() << std::endl;

            torch::Tensor qscores = qscores_vec[i].index(pos_idx).cpu();        //query scores for real data samples
            //std::cout << "qscores:" << qscores.sizes() << std::endl;
            if(sl==0)
            {
                realqscores_vec.push_back(qscores.cuda());
            }
            
            int nq = tquidxs_vec[i].numel();            
            //std::cout << "nq=" << nq << std::endl;
            auto qscores_access = qscores.accessor<float,2>();
            
            //class of the queries
            std::vector<int> qcls(nq);
            for(int v=0; v<nq; v++)
            {
                int qidx = tquidxs_vec[i][v].item<float>();            //get the index of the v-th query
                qcls[v] = c_vec[i][qidx];
            }

            cv::Mat qscoremat(ns, nq +1, CV_32F);
            cv::Mat qmask = cv::Mat::zeros(ns, nq +1, CV_8U);
            std::map<float, std::list<int> > softmax2samples;
            std::vector<float> sftmaxvals(ns);
            std::vector<std::list<int>::iterator> queuelocations(ns);                        
            
            for (int u=0; u<ns; u++)
            {             
                for(int v=0; v<=nq; v++)
                {
                    qscoremat.at<float>(u,v) = qscores_access[u][v];                 
                }                
            }
            
            //set up the masks for samples in the same frame
            for (int u=0; u<ns; u++)
            {
                if(outofqueue_vec[i][u])                
                {
                    //for each processed sample
                    int sc = c_vec[i][u];
                    auto timestmp = tm_s[u].item<float>();
                    //iterate over all unprocessed samples in the same frames
                    for(auto& u1: time2samples_vec[i][timestmp])
                    {                    
                        if(! outofqueue_vec[i][u1])
                        {
                            for(int v=0; v<nq; v++)
                            {
                                //mask all queries that have the same class 
                                //so not allowing u1 is assigned to those queries
                                if(qcls[v] == sc)
                                {
                                    qmask.at<uchar>(u1,v) = 1; 
                                }
                            }
                        }
                    }
                }
            }
            //std::cout << "mask set\n";
            //compute the softmax probs and set up the queue
            for (int u=0; u<ns; u++)
            {
                if(!outofqueue_vec[i][u])
                {
                    for(int v=0; v<=nq; v++)
                    {
                        qscoremat.at<float>(u,v) = qscores_access[u][v];
                        qmask.at<uchar>(u,v) = 0;
                    }

                    //compute softmax
                    int maxidx; 
                    double maxscore;
                    float softmaxval = getrowsoftmax(qscoremat, qmask, u, maxidx, maxscore); 
                    sftmaxvals[u] = softmaxval;
                    softmax2samples[softmaxval].push_back(u);
                    queuelocations[u] = softmax2samples[softmaxval].end();
                    queuelocations[u]--;

                    if(maxidx < nq)
                    {
                        c_vec[i][u] = qcls[maxidx];   //propgate label from queries 
                    }
                    else
                    {
                        //outlier
                        c_vec[i][u] = nc_vec[i];
                    }
                }                
            }      
            //std::cout << "queue set\n";

            int nsassigned = 0;
            while(! softmax2samples.empty() && nsassigned < nsassigned_max)
            {
                //find the top of the queue with max softmax value
                std::map<float, std::list<int> >::reverse_iterator qurbegin = softmax2samples.rbegin();
                //std::cout << "softmaxval=" << qurbegin->first << " " << softmax2samples.begin()->first << std::endl;
                int sample_idx = -1;      
                float softmaxval = -1;
                std::vector<int> keystodelete;
                for(;qurbegin != softmax2samples.rend(); qurbegin++)
                {
                    if(!qurbegin->second.empty())
                    {
                        sample_idx = qurbegin->second.front();
                        softmaxval = qurbegin->first;
                        qurbegin->second.pop_front();
                        break;
                    }

                    if(qurbegin->second.empty())
                    { 
                        keystodelete.push_back(qurbegin->first);
                    }                                    
                }

                //clean up the empty queues
                for(auto &ky : keystodelete)
                {
                    softmax2samples.erase(ky);
                }

                //std::cout << "sample_idx=" << sample_idx << " softmax=" << softmaxval << " c=" << cindxs[sample_idx] << std::endl;

                if(sample_idx <0)
                {
                    break;
                }

                outofqueue_vec[i][sample_idx] = 1;
                outofqueue_cnt[i] ++;
                nsassigned++;
                int sc = c_vec[i][sample_idx];

                //if not an outlier then recompute the softmax of the other samples in the same frame
                if (sc < nc_vec[i])
                {                
                    auto timestmp = tm_s[sample_idx].item<float>();
                    for(auto& u1: time2samples_vec[i][timestmp])
                    {                    
                        if(! outofqueue_vec[i][u1])
                        {
                            //update mask         
                            for(int v=0; v<nq; v++)
                            {
                                if(qcls[v] == sc)
                                {
                                    qmask.at<uchar>(u1,v) = 1;                        
                                }
                            }

                            float softmaxval_old = sftmaxvals[u1];                        
                            int old_c = c_vec[i][u1];

                            //update softmax and class
                            int maxidx; 
                            double maxscore;
                            float softmaxval_new = getrowsoftmax(qscoremat, qmask, u1, maxidx, maxscore);                              
                            
                            if(maxidx < nq)
                            {
                                c_vec[i][u1] = qcls[maxidx];   //propgate label from queries 
                            }
                            else
                            {
                                //outlier
                                c_vec[i][u1] = nc_vec[i];
                            }

                            //remove of the queue
                            softmax2samples[softmaxval_old].erase(queuelocations[u1]);

                            //reinsert into the queue
                            sftmaxvals[u1] = softmaxval_new;
                            softmax2samples[softmaxval_new].push_back(u1);
                            queuelocations[u1] = softmax2samples[softmaxval_new].end();
                            queuelocations[u1]--;       

                            //if(old_c!=cindxs[u1])
                            //{
                            //    std::cout << "(" << u1 << ", " <<tm_s[u1].item<float>() << ") old:" << old_c << ", " << softmaxval_old;
                            //    std::cout << " new:" << cindxs[u1] << "," << softmaxval_new << std::endl; 
                            //}
                        }                                                           
                    }                                
                }                        
            }  
            //std::cout << "queue done " << "ns=" << ns << " out of queue:" << outofqueue_cnt[i] << std::endl;
            
            //update the queries
            //use out-of-queue samples of inlier classes as queries
            std::vector<int64_t> qidxnew;
            for (int u=0; u<ns; u++)
            {
                if(outofqueue_vec[i][u] && c_vec[i][u] < nc_vec[i]) 
                {
                    qidxnew.push_back(u);
                }
            }
            tquidxs_vec[i] = torch::from_blob(qidxnew.data(),{qidxnew.size()}, torch::kLong).clone().cuda();
            
            if (outofqueue_cnt[i]<ns)
            {
                all_done = false;
            }            
        }
    }
    //std::cout << "assignment done\n";
        
    for(int i=0; i< m; i++)
    {
        auto qmaxindxs = torch::from_blob(c_vec[i].data(),{c_vec[i].size()}, torch::kLong).clone().cuda();
        //qscores = qscores.cuda();
        
        //at::Tensor qmaxscore,qmaxindxs;
        //std::tie<at::Tensor, at::Tensor>(qmaxscore,qmaxindxs) = qscores.max(1);
        //std::cout << "qmaxscore:\n" << qmaxscore << std::endl;
        //std::cout << "qmaxindxs:\n" << qmaxindxs << std::endl;
        
        auto qhardmax = torch::zeros({ns_vec[i], nc_vec[i]+1}).to(torch::kFloat).cuda();
        qhardmax = qhardmax.scatter(1,qmaxindxs.view({-1,1}).repeat({1,nc_vec[i]+1}),1);
        //std::cout << "qhardmax:" << qhardmax.sizes() << std::endl;
        
        qhardmax_vec.push_back(qhardmax);          
        //realqscores_vec.push_back(qscores);
        qlab_vec.push_back(qmaxindxs);
    }
    
    return qhardmax_vec;
}
