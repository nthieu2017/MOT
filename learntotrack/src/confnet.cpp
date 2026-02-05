#include "confnet.h"
#include "validate_tsetnet.h"
#include "json_utils.h"
#include <random>
#include <QDir>
#include <QJsonArray>
#include <QJsonDocument>
#include "tracksetsim.h"


std::shared_ptr<ConfNet> createConfNet(std::string netmodel, QJsonObject& io_parms)
{
    std::shared_ptr<TSetNet> trialnet;
    std::string trialmodelfile = io_parms["trialmodelfile"].toString().toStdString();
    
    //load trial model    
    QJsonObject tm_parms;
    loadTSetNet(trialmodelfile, trialnet, tm_parms, true);
    trialnet->eval();
    std::cout << "trial model loaded from " << trialmodelfile << std::endl;
    
    std::shared_ptr<ConfNet> cnet;
    
    if(netmodel== "AddOnRes50_dis_140_12_conf")
    {        
        cnet = std::shared_ptr<ConfNet>(new ConfNet(140, 12, 131));
        cnet->_trialnet = trialnet;
    }
    else
    {
        std::cout << "unrecognized conf model\n";
        exit(0);
    }
    
    io_parms["use_motion"] = tm_parms["use_motion"];
    io_parms["use_appearance"] = tm_parms["use_appearance"];
    io_parms["use_size"] = tm_parms["use_size"];
    io_parms["basenetfile"] = tm_parms["basenetfile"];
    io_parms["appfeature"] = tm_parms["appfeature"];
    
    return cnet;
}

int loadConfNet(std::string model_path, std::shared_ptr<ConfNet>& snet, QJsonObject& parms, bool create_newmodel)
{
    std::cout << "loading " << model_path << std::endl;
    torch::serialize::InputArchive in_archive, sarchive;
    in_archive.load_from(model_path);

    in_archive.read("model", sarchive);

    torch::IValue pval;
    in_archive.read("params", pval);
    std::string paramstr = pval.toStringRef();

    QJsonDocument d = QJsonDocument::fromJson(QString::fromStdString(paramstr).toUtf8());
    parms = d.object();

    std::string netmodel =  parms["netmodel"].toString().toStdString();
    if(netmodel.length()>0)
    {
        if(create_newmodel)
        {
            snet = createConfNet(netmodel, parms);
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

static at::Tensor DiceLoss(at::Tensor scores, at::Tensor targets, double smooth=0.1)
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

void test_confnet(std::shared_ptr<ConfNet> confnet, int multigpu, int batchsize, 
                  std::vector<std::vector<float>>& xtest, std::vector<std::vector<float>>& ytest_full, std::vector<std::string>& testbinfiles,
                     TrackingPerformanceStats& trPSt,  float&successrate,
                  std::vector<int>& worst_idx, std::string metric_learning_method, bool showprogress)
{
    //torch::NoGradGuard no_grad;
    confnet->eval();    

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

    int xdim = xtest[0].size();
    int ydim = ytest[0].size();
    
    int indim = confnet->trialnet()->input_dim();
    int ntest = ytest.size()>0 ? ytest.size() : testbinfiles.size();

    //std::cout << "xdim=" << xdim << std::endl;
    //std::cout << "indim=" << indim << std::endl;

    //long long int Nerr = 0;
    //long long int Nfn = 0;            //prob that distance between two points of same class exceeds the thershold
    //long long int Nfp = 0;            //prob that distance between two points of different classes is smaller than threshold
    //long long int nc = 0;
    
    //long long int Nclass_err = 0;
    //long long int Nsmpl = 0;

    double sap = 0;           //average precision of retrieving same class among nearest neighbors
    int nperfct = 0;
    int nap = 0;

    int nsuccess = 0;                       //count of success scenes
    int nscenes = 0;

    float thr = confnet->trialnet()->thr().item<float>();    

    int np1 = -1;
    std::vector<int> loc_errs;
    worst_idx.clear();
    
    for(int n0 = 0; n0 < ntest; n0 += batchsize)
    {
        if (showprogress)
        {
            int np = 100*n0/ntest;
            if(np > np1)
            {
                std::cout << np << "%.. done";
                std::cout << "\r" << std::flush;
                np1 = np ;
            }
        }
        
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
                       
        torch::Tensor trial_mask, conf_map;
        auto trialout = confnet->forward_conf(xtns, conf_map, trial_mask);        

        torch::Tensor trial_dist = torch::cdist(trialout, trialout).clamp(0);

        trial_dist = trial_dist.cpu();
        trial_mask = trial_mask.to(torch::kFloat).cpu();

        auto dist_access = trial_dist.accessor<float,3>();
        auto mask_access = trial_mask.accessor<float,2>();
            
        conf_map = conf_map.cpu();
        auto conf_access = conf_map.accessor<float,3>();

        for(int i=0; i< m; i++)
        {
            //i-th track set
            int ydim = batch_ytest[i].size();
            std::vector<int> mapx;
            for (int j=0; j<ydim; j++)
            {
                //collect the valid (unmasked) entries
                if(mask_access[i][j]==0)
                {
                    mapx.push_back(j);
                }
            }

            //clustering using output distances
            const int s = mapx.size();

            if(s<=1) continue;            

            cv::Mat dismat = cv::Mat(s, s, CV_32F);

            //compute pair classification errors
            int local_err = 0;
            for (int j=0; j< s; j++)
            {
                dismat.at<float>(j,j) = 0;
                for(int k =j+1; k<s; k++)
                {
                    float d = 0.5*(dist_access[i][mapx[j]][mapx[k]] + dist_access[i][mapx[k]][mapx[j]]);
                    float cf = 0.5*(conf_access[i][mapx[j]][mapx[k]] + conf_access[i][mapx[k]][mapx[j]]);

                    dismat.at<float>(j,k) = dismat.at<float>(k,j) = d;

                    bool wrong_class = (d<=thr && batch_ytest[i][mapx[j]] != batch_ytest[i][mapx[k]]) || 
                        (d>thr && batch_ytest[i][mapx[j]] == batch_ytest[i][mapx[k]]);
                    
                    if(wrong_class && cf < 0 )
                    {
                        trPSt.false_negative_pairs++;
                        local_err++;
                    }
                    else if(!wrong_class && cf > 0)
                    {
                        trPSt.false_positive_pairs++;
                        local_err++;
                    }
                    
                    if(wrong_class)
                    {
                        trPSt.groundtruth_postive_pairs++;
                    }                               
                    
                    //nc++;
                    trPSt.nobjpairs++;
                }
                
            }
            
            //Nclass_err += nclass_err;  
            //Nsmpl += s;
            trPSt.nobj += s;
            
            loc_errs.push_back(local_err);
            worst_idx.push_back(n0+i);

            if(local_err==0)
            {
                nsuccess++;
            }
            nscenes++;
        }
    }
    
    if (showprogress)
    {
        std::cout <<  "100%.. done\n";
    }

    //std::cout << "Nfn=" << Nfn << " Nfp=" << Nfp << " nc=" << nc << std::endl;
    //exit(0);
    
    std::sort(worst_idx.begin(), worst_idx.end(),
                  [&loc_errs](size_t k1, size_t k2){ return loc_errs[k1] > loc_errs[k2];});

    //err = 100.0*Nerr/nc;
    //fn = 100.0*Nfn/nc;
    //fp = 100.0*Nfp/nc;

    successrate = 100.0*nsuccess/nscenes;
}

void trainconfnet(QJsonObject root)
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

    std::string confmodelname = root["confmodelname"].toString().toStdString();
    std::cout << "Output conf model name:" << confmodelname << std::endl;
    std::string backup_dir = "confbk/" + confmodelname;
    std::string log_file = backup_dir + "/trainlog.txt";
    std::string best_model_file = backup_dir + "/best_model.pt";
    std::string lastest_model_file = backup_dir + "/latest_model.pt";
      

    int batchsize = 2200;
    get_parameter_json(root, "batchsize", batchsize);
    int accum_grad_steps = 1;
    get_parameter_json(root, "accum_grad", accum_grad_steps);
    float learning_rate = 0.01;
    get_parameter_json(root, "learning_rate", learning_rate, true);
    std::string Optim = "SGD";
    get_parameter_json(root, "optimizer", Optim, true);
    
    int eval_interval = 1000;
    get_parameter_json(root, "eval_interval", eval_interval);

    std::string netmodel = "PreNorm_140_12";
    get_parameter_json(root, "netmodel", netmodel, true);
    
    std::shared_ptr<ConfNet> confnet;          
    
    int start_iter = -1;
    get_parameter_json(root, "start_iter", start_iter);
    
    std::string trialmodelfile = root["trialmodelfile"].toString().toStdString();
    
    //create conf net
    confnet = createConfNet(netmodel, root);
        
    std::string pretrained_appmodel = "../vismetric/resnet50.pt";
    get_parameter_json(root, "pretrained_appmodel", pretrained_appmodel, true);
    confnet->load_pretrained_app(pretrained_appmodel);
    
    confnet->to(torch::kCUDA);
    
    //set appearance features 
    set_appfeature(root);
    
    //read train and test sequences
    std::vector<SequenceInfo> trainsequences;
    read_sequences_from_json(root, "trainsequences", trainsequences);     

    std::vector<SequenceInfo> testsequences;
    read_sequences_from_json(root, "testsequences", testsequences);
    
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
    
    float v_loss_weight = 0;
    get_parameter_json(root, "v_loss_weight", v_loss_weight);
    float resid_weight = 0;
    get_parameter_json(root, "resid_weight", resid_weight);
    float fp_weight = 1.0;
    get_parameter_json(root, "fp_weight", fp_weight);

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
    get_parameter_json(root, "noise", opt.tssp.sx);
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
    std::shared_ptr<torch::optim::Optimizer> optimizer = create_optimizer(confnet, learning_rate, Optim);    

    int max_noimprovements = 15;
    get_parameter_json(root, "max_noimprovements", max_noimprovements);
    

    float avloss = -1;

    if(batch_idx==0)
    {
        QDir().mkpath(QString::fromStdString(backup_dir));
        
        save_json(orgprms, backup_dir + "/" + "params.json");

        std::ofstream flog(log_file, std::ofstream::out);
        flog << "netmodel:" << netmodel << std::endl;
        flog << "metric_learning_method:" << metric_learning_method << std::endl;
        flog << "confmodelname:" << confmodelname << std::endl;
        flog << "trialmodelfile:" << trialmodelfile << std::endl;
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
        flog << "    iter       avloss           pair error        rec          prec          success\n";

        std::cout << "testing...\n";        
        TrackingPerformanceStats trPSt;
        float successrate;
        std::vector<int> worst_idx;
        test_confnet(confnet, multigpu, batchsize, xtest, ytest, testbinfiles, trPSt, successrate, 
                     worst_idx, metric_learning_method, true);
            
        //float test_err = 100*trPSt.pair_assigment_error();
        float test_err = 50*(2 - trPSt.pair_recall() - trPSt.pair_precision());
        float pair_recall = 100*trPSt.pair_recall();
        float pair_prec = 100*trPSt.pair_precision();
        std::cout << "test error = " << test_err << " rec=" << pair_recall << " prec=" << pair_prec 
            << " success=" << successrate << std::endl;

        flog << std::setw(10) << batch_idx << std::setw(15) << avloss << std::setw(15) << test_err
             << std::setw(15) << pair_recall << std::setw(15) << pair_prec 
            << std::setw(15) << successrate;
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
    
    float trial_thr = confnet->trialnet()->thr().item<float>();

    for(int it=0; it <maxiters; it++)
    {
        //snet->train();

        int naccum = 0;
        float loss_accum = 0;
        float loss_dis_accum = 0, loss_v_accum=0, loss_resid_accum=0;
        clock_t t_old = clock();

        for(auto& batch : *train_loader)
        {
            confnet->train();           
            //std::cout << "set train mode\n";

            at::Tensor data = batch.data.to(torch::kCUDA);
            at::Tensor lab_full = batch.target.to(torch::kCUDA);
            int nb = data.size(0);
            lab_full = lab_full.view({nb, -1, YLABDIM});
            auto lab = lab_full.slice(2,0,1);
            auto gt_vxy = lab_full.slice(2,1,3);
            auto gt_xy0 = lab_full.slice(2,3,5);
            //std::cout << "data size=" << data.sizes() << std::endl;

            //std::cout << "lab size=" << lab.sizes() << std::endl;
            //std::cout << lab[1].t() << std::endl;
            //std::cout << gt_vxy[1].t() << std::endl;

            auto non_neg = (lab >= 0).to(torch::kFloat);        //selects valid non-negative labels. labels -1 are the padded values

            //auto embd_n_mask  = multigpu > 0 ? torch::nn::parallel::data_parallel(snet, data) : snet->forward(data);
            at::Tensor trial_mask, conf_map;
            //auto out = snet->detach_mask(embd_n_mask, out_mask);
            auto trialout = confnet->forward_conf(data, conf_map, trial_mask);
            //std::cout << "out_mask=" << out_mask[1].view({1,-1}) << std::endl;
            //std::cout << "out size=" << out.sizes() << std::endl;            

            if(conf_map.sum().isnan().item<float>()==1)
            {
                std::cout << "out is nan\n";
                if(nan_number++>5)
                {
                    std::cout << "error\n";
                    exit(0);
                }

                continue;
            }
            else
            {
                nan_number = 0;
            }

            at::Tensor loss_dis;
            std::vector<at::Tensor> dis_vec;
            std::stringstream ssextra;

            for(int u = 0; u < nb; u++)
            {
                //std::cout << "u=" << u << std::endl;
                auto non_neg_s = non_neg.slice(0, u, u+1).squeeze(0);
                //auto data_s = data.slice(0, u, u+1).squeeze(0).view({-1,3});
                auto trialout_s = trialout.slice(0, u, u+1).squeeze(0);
                auto conf_s = conf_map.slice(0, u, u+1).squeeze(0);
                auto lab_s = lab.slice(0, u, u+1).squeeze(0);
                auto gt_v_s = gt_vxy.slice(0, u, u+1).squeeze(0);
                auto gt_x0_s = gt_xy0.slice(0, u, u+1).squeeze(0);
                //std::cout << non_neg_s.sizes()  << std::endl;
                auto pos_idx = torch::nonzero_numpy(non_neg_s)[0];            //indexes of data samples
                //std::cout << "out_s size " << out_s.sizes()  << std::endl;

                //data_s = data_s.index(pos_idx);
                gt_v_s = gt_v_s.index(pos_idx);
                gt_x0_s = gt_x0_s.index(pos_idx);
                trialout_s = trialout_s.index(pos_idx);
                conf_s = conf_s.index(pos_idx).permute({1,0});
                conf_s = conf_s.index(pos_idx).permute({1,0});
                //std::cout << "conf_s size " << conf_s.sizes()  << std::endl;
                lab_s = lab_s.index(pos_idx);

                int n = pos_idx.numel();

                if(n<=1) continue;

                //std::cout << "gt_v_s size=" << gt_v_s.sizes() << std::endl;
                //std::cout << "out_s size=" << out_s.sizes() << std::endl;
                //std::cout << "data_s size=" << data_s.sizes() << std::endl;

                torch::Tensor err_dis;          //distance error

                if(metric_learning_method == "Naive")
                {
                    auto cf = torch::sigmoid(conf_s);  //pair-wise distances
                    auto trial_dist = torch::cdist(trialout_s, trialout_s);

                    auto labrep = lab_s.repeat({1, n});
                    auto wrong_class = torch::logical_or( torch::logical_and(labrep != (labrep.t()), trial_dist < trial_thr) ,
                         torch::logical_and(labrep == (labrep.t()),  trial_dist > trial_thr) );
                    //std::cout << "labdiff\n=" << lab_diff << std::endl;

                     err_dis = torch::mse_loss(cf, wrong_class.to(torch::kFloat));
                }
                else if(metric_learning_method=="Contrastive")
                {
                    auto trial_dist = torch::cdist(trialout_s, trialout_s);                    
                    auto labrep = lab_s.repeat({1, n});

                    const float marg = 1;
                    auto wrong_class = torch::logical_or( torch::logical_and(labrep != (labrep.t()),  trial_dist < trial_thr) ,
                        torch::logical_and(labrep == (labrep.t()), trial_dist > trial_thr) );
                                        
                    std::cout << "min:" << conf_s.min().item<float>() << " max:" << conf_s.max().item<float>() << " thr=" << confnet->disthr << " " << confnet->is_training() <<" " << confnet->_trialnet->is_training()<< " " << confnet->disthr.requires_grad() << std::endl;
                    //err_dis = DiceLoss(cf, wrong_class.to(torch::kFloat));
                    //err_dis = torch::mse_loss(cf, wrong_class.to(torch::kFloat)); 
                    
                    auto zf = torch::zeros(wrong_class.sizes()).to(torch::kFloat).cuda();
                    auto fneg = torch::where(wrong_class, torch::relu( -conf_s + 0.5*marg),zf).sum();                    
                    auto fpos = torch::where(wrong_class, zf, torch::relu(0.5*marg + conf_s) ).sum();
                    auto gtpos = 0.01 + wrong_class.to(torch::kFloat).sum()*0.5*marg;
                    //std::cout << "fneg=" << fneg << std::endl;
                    //std::cout << "fpos=" << fpos << std::endl;
                    //std::cout << "gtpos=" << gtpos << std::endl;
                    //auto rec_err = fneg/gtpos;
                    //auto prec_err = fpos/(gtpos - fneg + fpos);
                    //auto err = rec_err + prec_err;
                    err_dis = fneg/gtpos + fpos/(n*n*0.5*marg - gtpos);
                    
                    
                    //auto err = torch::where(wrong_class, torch::relu(-conf_s + 0.5*marg),
                    //            fp_weight*torch::relu(0.5*marg + conf_s) )/(0.5 + 0.5*fp_weight);
                    //std::cout << "err size=" << err.sizes() << std::endl;
                    //if (u==0) ssextra << "thr=" << std::setw(6) << std::setprecision(4) << confnet->thr().item<float>();
                    //err_dis = err.mean();
                }
                

                //std::cout << "err_dis=\n" << err_dis << std::endl;
                dis_vec.push_back(err_dis.view({1}));
            }

            if(dis_vec.empty())
            {
                continue;
            }

            loss_dis = torch::cat(dis_vec).mean();

            at::Tensor loss = loss_dis;

            loss /= accum_grad_steps;

            AT_ASSERT(!std::isnan(loss.template item<float>()));

            loss.backward();

            loss_accum += loss.item<float>();

            if(++naccum==accum_grad_steps)
            {
                optimizer->step();

                if(it==0)
                {
                    avloss = loss_accum;
                }
                else
                {
                    avloss = 0.1*loss_accum + 0.9*avloss;
                }


                std::cout << std::setw(10) << batch_idx << " Loss:" << std::setw(6) << std::setprecision(4) << std::fixed << loss_accum 
                    << " " << ssextra.str()
                    << " avLoss:" << std::setw(6) << std::setprecision(4) << std::fixed <<avloss << std::endl;

                //exit(0);

                //std::cout << "batch_idx=" << batch_idx << std::endl;
                //std::cout << "time per step: " << (clock() - t_old) / (double) CLOCKS_PER_SEC << std::endl;
                t_old = clock();

                if (batch_idx>0 && (batch_idx % eval_interval == 0) )
                {
                    std::cout << "testing...\n";
                    
                    TrackingPerformanceStats trPSt;
                    float successrate;
                    std::vector<int> worst_idx;
                    test_confnet(confnet, multigpu, batchsize, xtest, ytest, testbinfiles, trPSt, successrate, 
                                 worst_idx, metric_learning_method, true);
                    //float test_err = 100*trPSt.pair_assigment_error();
                    float test_err = 50*(2 - trPSt.pair_recall() - trPSt.pair_precision());
                    float pair_recall = 100*trPSt.pair_recall();
                    float pair_prec = 100*trPSt.pair_precision();
                    std::cout << "test error = " << test_err << " rec=" << pair_recall << " prec=" << pair_prec 
                        << " success=" << successrate << std::endl;                   

                    std::ofstream flog(log_file, std::ofstream::out | std::ofstream::app);
                    flog << std::setw(10) << batch_idx << std::setw(15) << avloss << std::setw(15) << test_err
                         << std::setw(15) << pair_recall << std::setw(15) << pair_prec 
                        << std::setw(15) << successrate;

                    if(test_err < test_err_min)
                    {
                        test_err_min = test_err;
                        //torch::save(snet, ss.str());
                        saveTSetNet(best_model_file, confnet, trainparms);

                        std::cout << "best model saved\n";
                        flog << "       best model saved";
                        noimprovements = 0;
                    }
                    else
                    {
                        noimprovements++;
                    }

                    //torch::save(snet, ss.str());
                    saveTSetNet(lastest_model_file, confnet, trainparms);

                    if(noimprovements > max_noimprovements)
                    {
                        //torch::load(snet, backup_dir + "/" + "best_model.pt");
                        try
                        {
                            QJsonObject parms;
                            loadConfNet(best_model_file, confnet, parms, false);      //create_newmodel= false
                            confnet->to(torch::kCUDA);
                            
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
                        loadConfNet(best_model_file, confnet, parms);
                        confnet->to(torch::kCUDA);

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

                optimizer->zero_grad();
                naccum = 0;
                loss_accum = 0;
                loss_dis_accum = loss_v_accum = loss_resid_accum = 0;
            }
        }
    }
}