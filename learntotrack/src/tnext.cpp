#include "tnext.h"
#include "validate_tsetnet.h"
#include "json_utils.h"
#include "tracksetsim.h"
#include "hungarian.h"
#include <QDir>
#include <QJsonArray>
#include <QJsonDocument>
#include "trackvisualizer.h"

int find_consecutive_positions(torch::Tensor& out_s, torch::Tensor& out_s_mask, std::vector<float>& xtest, std::vector<int>& mapx,
                               std::vector<int>& mapnext, std::vector<int>& i2c_map, int& kk, std::vector<std::list<int>>& clts, cv::Mat& CC)
{
    auto pos_idx = torch::nonzero_numpy(out_s_mask == 0)[0];            //indexes of data samples
    //std::cout << "pos_idx:" << pos_idx << std::endl;

    const int s = pos_idx.numel();
    if(s==0) return 0;

    int ydim = out_s.size(1) - 1;

    mapx.resize(s);
    for (int j=0; j<s; j++)
    {
         mapx[j] = pos_idx[j].item<float>();
    }

    //clustering using output distances

    //std::cout << mapx << std::endl;

    auto et_idx = (torch::ones({1})*(ydim)).to(torch::kLong).cuda();     //add the extra index for track end
    auto pos_idx_et = torch::cat({pos_idx, et_idx});
    //std::cout << "pos_idx_et:" << pos_idx_et << std::endl;

    out_s = out_s.index(pos_idx);
    out_s = out_s.index_select(1, pos_idx_et);
    //std::cout << "out_s size:" << out_s.sizes() << std::endl;
    auto out_dist_s = - torch::log_softmax(out_s, 1);
    auto out_max = out_dist_s.max();
    //std::cout << "out max=" << out_max << std::endl;

    out_dist_s = out_dist_s.cpu();
    auto dist_access = out_dist_s.accessor<float,2>();


    //cost matrix for consecutivity
    CC = cv::Mat(s, 2*s, CV_64F);

    for (int j=0; j< s; j++)
    {
        for(int k = 0; k<s; k++)
        {
            CC.at<double>(j,s + k) = dist_access[j][s];
        }

        for(int k = 0; k<s; k++)
        {
            if(xtest[mapx[j]*3] < xtest[mapx[k]*3])
            {
                CC.at<double>(j,k) = dist_access[j][k];
            }
            else
            {
                CC.at<double>(j,k) = 2000 + out_max.item<float>();
            }
        }
    }

    hungarian_cv(CC, mapnext);

    std::vector<int> mapprev(s, -1);
    for (int j=0; j< s; j++)
    {
        int k = mapnext[j];
        if(k < s)
        {
            mapprev[k] = j;
        }
    }

    //extract clusters of consecutive elements
    i2c_map.resize(s, -1);
    kk = 0;
    clts.clear();

    while(1)
    {
        int jnew = -1;
        for (int j=0; j< s; j++)
        {
            if(i2c_map[j] < 0)
            {
                jnew = j;
                break;
            }
        }

        if(jnew >=0)
        {
            i2c_map[jnew] = kk;
            std::list<int> cids;
            cids.push_back(jnew);

            int jnext = mapnext[jnew];
            while(jnext < s)
            {
                i2c_map[jnext] = i2c_map[jnew];
                cids.push_back(jnext);
                jnext = mapnext[jnext];
            }

            int jprev = mapprev[jnew];
            while(jprev>=0)
            {
                i2c_map[jprev] = i2c_map[jnew];
                cids.push_front(jprev);
                jprev = mapprev[jprev];
            }

            clts.push_back(cids);

            kk++;
        }
        else
        {
            break;
        }
    }

    return s;
}

void test_TSetNext(std::shared_ptr<TSetNext> snet, int batchsize, std::vector<std::vector<float>>& xtest, std::vector<std::vector<float>>& ytest_full,
                     float& err, float& fp, float& fn, std::string metric_learning_method)
{
    //torch::NoGradGuard no_grad;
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

    int xdim = xtest[0].size();
    int ydim = ytest[0].size();
    int ntest = ytest.size();

    err = 0;
    fn = fp =0;
    int nc = 0;

    for(int n0 = 0; n0 < ntest; n0 += batchsize)
    {
        int m = ntest - n0;
        if(m > batchsize)
        {
            m = batchsize;
        }
        std::vector<at::Tensor> vx, vlab;
        for(int i=0; i< m; i++)
        {
            auto ts = torch::from_blob(xtest[n0 + i].data(),{1,xdim}, torch::kFloat).clone();
            vx.push_back(ts);

            auto tlab = torch::from_blob(ytest[n0 + i].data(),{1,ydim,1}, torch::kFloat).clone();
            vlab.push_back(tlab);
        }

        auto xtns = torch::cat(vx).cuda();
        //std::cout << "xtns size=" << xtns.sizes() << std::endl;
        torch::Tensor out_mask;
        //auto out = - torch::log_softmax(snet->forward_mask(xtns, out_mask), 1);
        auto out = snet->forward_mask(xtns, out_mask);

        for(int i=0; i< m; i++)
        {
            auto out_s = out.slice(0, i, i+1).squeeze(0);
            auto out_s_mask = out_mask.slice(0, i, i+1).squeeze(0);
            //std::cout << "out_s size:" << out_s.sizes() << std::endl;
            //std::cout << "out_s_mask size:" << out_s_mask.sizes() << std::endl;

            std::vector<int> mapx, i2c_map;
            int kk;
            std::vector<std::list<int>> clts;
            cv::Mat CC;
            std::vector<int> mapnext;
            const int s = find_consecutive_positions(out_s, out_s_mask, xtest[n0+i], mapx,mapnext, i2c_map, kk, clts, CC);
            if(s==0) continue;

            for (int j=0; j< s; j++)
            {
                int c_j =  i2c_map[j];
                for(int k =j+1; k<s; k++)
                {
                    int c_k = i2c_map[k];
                    if(c_j == c_k && ytest[n0 + i][mapx[j]] != ytest[n0 + i][mapx[k]])
                    {
                        err++;
                        fp++;
                    }
                    else if(c_j != c_k && ytest[n0 + i][mapx[j]] == ytest[n0 + i][mapx[k]])
                    {
                        err++;
                        fn++;
                    }
                    nc++;
                }
            }
        }
    }

    err = 100.0*err/nc;
    fn = 100.0*fn/nc;
    fp = 100.0*fp/nc;
}

std::shared_ptr<TSetNext> createTSetNext(std::string netmodel)
{
    if(netmodel== "TSetNext_140_12")
    {
        std::shared_ptr<TSetNext> snet = std::shared_ptr<TSetNext>(new TSetNext(140,12, 12));
        return snet;
    }
    else if(netmodel== "TSetNext_72_12")
    {
        std::shared_ptr<TSetNext> snet = std::shared_ptr<TSetNext>(new TSetNext(72,12, 12));
        return snet;
    }
    else if(netmodel== "TSetNext_240_12")
    {
        std::shared_ptr<TSetNext> snet = std::shared_ptr<TSetNext>(new TSetNext(240,12, 12));
        return snet;
    }
    else if(netmodel== "TSetNext_140_24_12")
    {
        std::shared_ptr<TSetNext> snet = std::shared_ptr<TSetNext>(new TSetNext(140,24, 12));
        return snet;
    }
    else if(netmodel== "TSetNext_140_24")
    {
        std::shared_ptr<TSetNext> snet = std::shared_ptr<TSetNext>(new TSetNext(140,24, 24));
        return snet;
    }
}

void traintsetnext(QJsonObject root)
{
    int batch_idx = 0;
    float test_err_min = 100;

    int seed = -1;
    get_parameter_json(root, "seed", seed, true);
    if(seed>=0)
    {
        set_seed(seed);
    }

    std::string modelbasename = root["modelname"].toString().toStdString();

    int simulated_motion = 1;
    get_parameter_json(root, "simulated_motion", simulated_motion);

    int batchsize = 2200;
    get_parameter_json(root, "batchsize", batchsize);

    float v_loss_weight = 0;
    get_parameter_json(root, "v_loss_weight", v_loss_weight);
    float resid_weight = 0;
    get_parameter_json(root, "resid_weight", resid_weight);
    float fp_weight = 1.0;
    get_parameter_json(root, "fp_weight", fp_weight);

    int eval_interval = 1000;
    get_parameter_json(root, "eval_interval", eval_interval);

    std::string netmodel = "TSetNext_140_12";
    get_parameter_json(root, "netmodel", netmodel);
    std::shared_ptr<TSetNext> snet = createTSetNext(netmodel);
    //std::cout << *snet << std::endl;
    //exit(0);
    
    set_appfeature(root);
    std::vector<SequenceInfo> trainsequences;
    read_sequences_from_json(root, "trainsequences", trainsequences);     

    std::vector<SequenceInfo> testsequences;
    read_sequences_from_json(root, "testsequences", testsequences);  

    std::string init_modelfile;
    get_parameter_json(root, "init_modelfile", init_modelfile);

    if(init_modelfile.length()>0)
    {
        torch::load(snet, init_modelfile);
        std::cout << "model loaded from " << init_modelfile << std::endl;
    }

    snet->to(torch::kCUDA);

    std::string metric_learning_method = "Naive";
    get_parameter_json(root, "metric_learning", metric_learning_method);
    std::cout << "metric_learning_method=" << metric_learning_method << std::endl;

    TrackSetOptions opt;
    opt.simul = simulated_motion;
    get_parameter_json(root, "p_static", opt.tssp.p_static);
    get_parameter_json(root, "numtargets", opt.maxntracks);
    get_parameter_json(root, "noise", opt.tssp.sx);
    opt.tssp.sy = opt.tssp.sx;
    get_parameter_json(root, "maxocclength", opt.maxocclength);
    get_parameter_json(root, "vmax", opt.tssp.vxmax);
    opt.tssp.vymax = opt.tssp.vxmax;
    get_parameter_json(root, "max_data_length", opt.max_data_length);
    get_parameter_json(root, "p_difclt", opt.tssp.p_difficult);

    //training data
    if(!opt.simul)
    {
        //if using appearance
        parse_train_sequences(trainsequences);
    }
    TrackSet traindata(trainsequences, opt);

    auto train_set = traindata.map(torch::data::transforms::Stack<>());
    std::cout << "train set loaded\n";

    auto train_loader = torch::data::make_data_loader<torch::data::samplers::StreamSampler>(std::move(train_set), batchsize);

    //testing data
    int ntest = 2000;
    get_parameter_json(root, "ntest", ntest);
    std::vector<std::vector<float>> xtest;
    std::vector<std::vector<float>> ytest;
    get_parameter_json(root, "testnoise", opt.tssp.sx);
    opt.tssp.sy = opt.tssp.sx;
    if(opt.simul)
    {
        simul_trackset(ntest, xtest, ytest, opt);
    }
    else
    {
        simulapp_trackset(ntest, traindata.seqInfs, xtest, ytest, opt);
    }

    int maxiters = 1000000;
    get_parameter_json(root, "maxiterations", maxiters);

    double learning_rate = 0.01;
    get_parameter_json(root, "learning_rate", learning_rate);
    //std::cout << "learning_rate:" << learning_rate << std::endl;
    torch::optim::SGD optimizer(snet->parameters(), torch::optim::SGDOptions(learning_rate).momentum(0.5));

    int max_noimprovements = 15;
    get_parameter_json(root, "max_noimprovements", max_noimprovements);

    std::string backup_dir = "backup/" + modelbasename;
    std::string log_file = backup_dir + "/" + "trainlog.txt";

    float avloss = -1;

    if(batch_idx==0)
    {
        QDir().mkpath(QString::fromStdString(backup_dir));

        std::ofstream flog(log_file, std::ofstream::out);
        flog << "    iter       avloss           test error         fn          fp\n";


        std::cout << "testing...\n";
        float test_err=0;
        float fp, fn;
        test_TSetNext(snet, batchsize, xtest, ytest, test_err, fp, fn, metric_learning_method);
        std::cout << "test error = " << test_err << " fn=" << fn << " fp=" << fp << std::endl;

        flog << std::setw(10) << batch_idx << std::setw(15) << avloss << std::setw(15) << test_err
             << std::setw(15) << fn << std::setw(15) << fp ;
        flog << std::endl;

        test_err_min = test_err;

        flog.close();
    }

    QJsonObject train_states;
    std::string statefile = backup_dir + "/" + "states.json";
    train_states["eval_interval"] = eval_interval;
    train_states["learning_rate"] = learning_rate;
    train_states["max_noimprovements"] = max_noimprovements;
    train_states["reload_last_best"] = 0;
    save_json(train_states, statefile);

    int noimprovements = 0;
    int nan_number = 0;

    for(int it=0; it <maxiters; it++)
    {
        //snet->train();

        for(auto& batch : *train_loader)
        {
            snet->train();
            //std::cout << "set train mode\n";

            at::Tensor data = batch.data.to(torch::kCUDA);
            at::Tensor lab_full = batch.target.to(torch::kCUDA);
            int nb = data.size(0);
            lab_full = lab_full.view({nb, -1, YLABDIM});
            auto lab = lab_full.slice(2,0,1);
            auto nextidx = lab_full.slice(2,5,6);
            //std::cout << "data size=" << data.sizes() << std::endl;

            //std::cout << "lab size=" << lab.sizes() << std::endl;
            //std::cout << "lab=\n" << lab[1].t() << std::endl;
            //std::cout << "nextidx=\n" << nextidx[1].t() << std::endl;

            auto non_neg = (lab >= 0).to(torch::kFloat);        //selects valid non-negative labels. labels -1 are padded values

            torch::Tensor out_mask;

            optimizer.zero_grad();

            auto out  = snet->forward_mask(data, out_mask);
            //std::cout << "out_mask=" << out_mask[1].view({1,-1}) << std::endl;
            //std::cout << "out size=" << out.sizes() << std::endl;
            //std::cout << "out_mask size=" << out_mask.sizes() << std::endl;

            if(out.sum().isnan().item<float>()==1)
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

            std::vector<at::Tensor> dis_vec;

            for(int u = 0; u < nb; u++)
            {
                //std::cout << "u=" << u << std::endl;
                auto non_neg_s = non_neg.slice(0, u, u+1).squeeze(0);
                auto out_s = out.slice(0, u, u+1).squeeze(0);
                auto nextidx_s = nextidx.slice(0, u, u+1).squeeze(0);

                //if (u<3) continue;

                //std::cout << "nextidx_s\n:" << nextidx_s.t() << std::endl;

                //std::cout << non_neg_s.sizes()  << std::endl;
                auto pos_idx = torch::nonzero_numpy(non_neg_s)[0];            //indexes of data samples
                int n = pos_idx.numel();

                nextidx_s = nextidx_s.index(pos_idx);
                nextidx_s  = nextidx_s.masked_fill(nextidx_s==-1, nextidx.size(1));
                //std::cout << "nextidx_s\n:" << nextidx_s.view({1,-1})  << std::endl;
                auto nextidx_s_r = nextidx_s.repeat({1, n + 1});
                //std::cout << "nextidx_s_r\n:" << nextidx_s_r << std::endl;

                //std::cout << "pos_idx\n: " << pos_idx.view({1,-1}) << std::endl;
                auto et_idx = (torch::ones({1})*(nextidx.size(1))).to(torch::kLong).cuda();     //add the extra index for track end
                auto pos_idx_et = torch::cat({pos_idx, et_idx});
                //std::cout << "pos_idx_et: " << pos_idx_et << std::endl;

                auto pos_idx_et_r = pos_idx_et.view({1,-1}).repeat({n, 1});
                //std::cout << "pos_idx_et_r: " << pos_idx_et_r << std::endl;

                out_s = out_s.index(pos_idx);
                out_s = out_s.index_select(1, pos_idx_et);
                //std::cout << "out_s size " << out_s.sizes()  << std::endl;

                auto target_prob = (nextidx_s_r == pos_idx_et_r).to(torch::kFloat);
                //std::cout << "target_prob: " << target_prob << std::endl;
                auto target_idx = torch::argmax(target_prob, 1);
                //std::cout << "target_idx: " << target_idx << std::endl;

                if(n<=1) continue;

                //std::cout << "gt_v_s size=" << gt_v_s.sizes() << std::endl;
                //std::cout << "out_s size=" << out_s.sizes() << std::endl;
                //std::cout << "data_s size=" << data_s.sizes() << std::endl;


                auto outsft = torch::log_softmax(out_s, 1);
                //std::cout << "outsft size " << outsft.sizes()  << std::endl;


                torch::Tensor err_dis = torch::nll_loss(outsft, target_idx);          //distance error
                //std::cout << "err_dis: " << err_dis << std::endl;

                dis_vec.push_back(err_dis.view({1}));

            }

            auto loss = torch::cat(dis_vec).mean();


            AT_ASSERT(!std::isnan(loss.template item<float>()));

            loss.backward();

            optimizer.step();

            if(it==0)
            {
                avloss = loss.item<float>();
            }
            else
            {
                avloss = 0.1*loss.template item<float>() + 0.9*avloss;
            }


            std::printf(
                            "\r     %ld Loss: %.4f   avLoss: %.4f\n",
                            batch_idx, loss.template item<float>(),  avloss);


            //exit(0);


            if (batch_idx>0 && (batch_idx % eval_interval == 0) )
            {
                QDir().mkpath(QString::fromStdString(backup_dir));

                std::cout << "testing...\n";
                float test_err=0;
                float fp, fn;
                test_TSetNext(snet, batchsize, xtest, ytest, test_err, fp, fn, metric_learning_method);
                std::cout << "test error = " << test_err << " fn=" << fn << " fp=" << fp << std::endl;

                std::ofstream flog(log_file, std::ofstream::out | std::ofstream::app);
                flog << std::setw(10) << batch_idx << std::setw(15) << avloss << std::setw(15) << test_err
                     << std::setw(15) << fn << std::setw(15) << fp ;


                if(test_err < test_err_min)
                {
                    test_err_min = test_err;
                    std::stringstream ss;
                    ss << backup_dir << "/" << "best_model.pt";
                    torch::save(snet, ss.str());
                    std::cout << "best model saved\n";
                    flog << "       best model saved";
                    noimprovements = 0;
                }
                else
                {
                    noimprovements++;
                }
                std::stringstream ss;
                ss << backup_dir << "/" << "latest_model.pt";
                torch::save(snet, ss.str());

                if(noimprovements > max_noimprovements)
                {
                    torch::load(snet, backup_dir + "/" + "best_model.pt");
                    snet->to(torch::kCUDA);

                    std::cout << "reloaded previous best model\n";
                    flog << "    reloaded previous best model";

                    //reduce learning rate
                    learning_rate *= 0.5;
                    if(learning_rate < 1e-10) exit(0);
                    noimprovements = 0;
                    for (auto &group : optimizer.param_groups())
                        {
                            if(group.has_options())
                            {
                                auto &options = static_cast<torch::optim::SGDOptions &>(group.options());
                                //options.lr(options.lr() * (1.0 - rate));
                                options.lr(learning_rate);
                                train_states["learning_rate"] = learning_rate;
                                save_json(train_states, statefile);
                                std::cout << "changed learning rate=" << options.lr() << std::endl;
                                flog << "   changed LR=" << options.lr() ;
                            }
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

                    torch::load(snet, backup_dir + "/" + "best_model.pt");
                    snet->to(torch::kCUDA);

                    std::cout << "reloaded previous best model\n";
                    flog << "    reloaded previous best model";

                    save_json(train_states, statefile);
                }

                if(fabs(train_states["learning_rate"].toDouble() - learning_rate) > 1e-10)
                {
                    learning_rate = train_states["learning_rate"].toDouble();
                    for (auto &group : optimizer.param_groups())
                        {
                            if(group.has_options())
                            {
                                auto &options = static_cast<torch::optim::SGDOptions &>(group.options());
                                //options.lr(options.lr() * (1.0 - rate));
                                options.lr(learning_rate);
                                std::cout << "changed learning rate=" << options.lr() << std::endl;
                                flog << "   changed LR=" << options.lr() ;
                            }
                        }
                }


                flog << std::endl;
                flog.close();
            }

            batch_idx++;
        }
    }
}

int twoway_consecutive_positions(std::shared_ptr<TSetNext> snet, std::vector<float>& xin, std::vector<int>& mapx, std::vector<int>& mapnext,
                               std::vector<int>& i2c_map, int& kk, std::vector<std::list<int>>& clts, cv::Mat& CC)
{
    std::vector<float> x_rv;

    int n = xin.size()/3;

    float max_t = -1000;
    for(int i=0; i<n; i++)
    {
        float t = xin[3*i];

        if(t>=0 && t > max_t)
        {
            max_t = t;
        }
    }

    for(int i=0; i<n; i++)
    {
        float t = xin[3*i];

        if(t>=0)
        {
            t = max_t - t;
        }

        x_rv.push_back(t);
        x_rv.push_back(xin[3*i + 1]);
        x_rv.push_back(xin[3*i + 2]);
    }

    auto ts1 = torch::from_blob(xin.data(),{1,xin.size()}, torch::kFloat).clone();
    ts1 = ts1.unsqueeze(0).cuda();

    torch::Tensor out_mask1;
    auto out1 = snet->forward_mask(ts1, out_mask1);

    out1 = out1.squeeze(0);
    out_mask1 = out_mask1.squeeze(0);

    std::vector<int> mapx1, i2c_map1;
    int kk1;
    std::vector<std::list<int>> clts1;
    cv::Mat CC1;
    std::vector<int> mapnext1, xnext(n, -1);
    const int m1 = find_consecutive_positions(out1, out_mask1, xin, mapx1, mapnext1, i2c_map1, kk1, clts1, CC1);

    for(int j=0; j<m1; j++)
    {
        int i = mapx1[j];
        if(mapnext1[j] < m1)
        {
            int i_next = mapx1[mapnext1[j]];
            xnext[i] = i_next;
        }
    }
    std::cout << "xnext=\n" << xnext << std::endl;

    auto ts2 = torch::from_blob(x_rv.data(),{1,x_rv.size()}, torch::kFloat).clone();
    ts2 = ts2.unsqueeze(0).cuda();

    torch::Tensor out_mask2;
    auto out2 = snet->forward_mask(ts2, out_mask2);

    out2 = out2.squeeze(0);
    out_mask2 = out_mask2.squeeze(0);

    std::vector<int> mapx2, i2c_map2;
    int kk2;
    std::vector<std::list<int>> clts2;
    cv::Mat CC2;
    std::vector<int> mapnext2, xprev(n, -1);
    const int m2 = find_consecutive_positions(out2, out_mask2, x_rv, mapx2, mapnext2, i2c_map2, kk2, clts2, CC2);

    for(int j=0; j<m2; j++)
    {
        int i = mapx2[j];
        if(mapnext2[j] < m2)
        {
            int i_prev = mapx2[mapnext2[j]];
            xprev[i] = i_prev;
        }
    }

    std::cout << "xprev=\n" << xprev << std::endl;

    std::vector<float> xnew = xin;

    std::cout << "outliers:\n";
    for(int i=0; i<n; i++)
    {
        bool outlier = false;
        if(xnext[i] >=0)
        {
            if(xprev[xnext[i]] != i)
            {
                std::cout << i << " ";
                outlier = true;
            }
        }

        if(outlier)
        {
            xnew[3*i] = -1;
        }
    }
    std::cout << std::endl;

    auto ts = torch::from_blob(xnew.data(),{1,xnew.size()}, torch::kFloat).clone();
    ts = ts.unsqueeze(0).cuda();

    torch::Tensor out_mask;
    auto out = snet->forward_mask(ts, out_mask);

    out = out.squeeze(0);
    out_mask = out_mask.squeeze(0);

    return find_consecutive_positions(out, out_mask, xnew, mapx, mapnext, i2c_map, kk, clts, CC);
}

void validatesetnext(QJsonObject root, int seed)
{
    std::string modelfilename = root["modelname"].toString().toStdString();

    int ntest = 2000;
    get_parameter_json(root, "numtestsamples", ntest);

    int batchsize = ntest;
    get_parameter_json(root, "batchsize", batchsize);
    
    double timestep = 10;
    double normimsize = 400;

    int simulated_motion = 1;
    get_parameter_json(root, "simulated_motion", simulated_motion);

    std::string metric_learning_method = "Semihard";
    get_parameter_json(root, "metric_learning", metric_learning_method);

    std::string netmodel = "TSetNext_140_12";
    get_parameter_json(root, "netmodel", netmodel);
    std::shared_ptr<TSetNext> snet = createTSetNext(netmodel);
    
    set_appfeature(root);
    
    //read the test sequences
    std::vector<SequenceInfo> testsequences;
    read_sequences_from_json(root, "testsequences", testsequences);  

    torch::load(snet, modelfilename);
    std::cout << "model loaded from " << modelfilename << std::endl;
    snet->eval();
    const int indim = snet->input_dim();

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

    if(datafiles.empty())
    {
        if(seed>=0) set_seed(seed);

        TrackSetOptions opt;
        get_parameter_json(root, "noise", opt.tssp.sx);
        opt.tssp.sy = opt.tssp.sx;
        get_parameter_json(root, "p_static", opt.tssp.p_static);
        get_parameter_json(root, "numtargets", opt.maxntracks);
        get_parameter_json(root, "maxocclength", opt.maxocclength);
        get_parameter_json(root, "vmax", opt.tssp.vxmax);
        opt.tssp.vymax = opt.tssp.vxmax;

        std::vector<std::vector<float>> xtest;
        std::vector<std::vector<float>> ytest_full;

        if(simulated_motion)
        {
            simul_trackset(ntest, xtest, ytest_full, opt);
        }
        else
        {
            //if using appearance
            parse_train_sequences(testsequences);
            simulapp_trackset(ntest, testsequences, xtest, ytest_full, opt);
        }

        float test_err=0;
        float fp, fn;
        test_TSetNext(snet, batchsize, xtest, ytest_full, test_err, fp, fn, metric_learning_method);
        std::cout << "test error = " << test_err << " fn=" << fn << " fp=" << fp << std::endl;

        std::set<int> sidset = {15, 25, 31};
        for(auto & sidx: sidset)
        {
            //std::cout << "        y= " << ytest[sidx] << std::endl;
            std::vector<int> labin;
            int ymax=-1;
            for(int i=0; i< ytest_full[sidx].size()/YLABDIM; i++)
            {
                int y = ytest_full[sidx][YLABDIM*i];
                labin.push_back(y);
                if(y>ymax)
                {
                    ymax = y;
                }
            }
            xins.push_back(xtest[sidx]);
            labins.push_back(labin);
        }
    }
    else
    {
        int nskip = 1;
        get_parameter_json(root, "nskip", nskip);

        for(auto &fname : datafiles)
        {
            std::vector<float> xin;
            std::ifstream fx(fname, std::ifstream::in);

            if(fx.is_open())
            {
                int cnt = 0;
                while (! fx.eof())
                {
                    float t, x, y;
                    fx >> t;
                    fx >> x;
                    fx >> y;
                    if(fx.good())
                    {
                        if((cnt++ % nskip == 0))
                        {
                            xin.push_back(t);
                            xin.push_back(x);
                            xin.push_back(y);
                        }
                    }
                }
                std::cout <<fname << ":" << xin.size() << " elemenst read\n";
                fx.close();
            }
            xins.push_back(xin);
            labins.push_back(std::vector<int>());
        }
    }

    std::set<int> selected_objects;
    std::string selected_objects_str;
    get_parameter_json(root, "selected_objects", selected_objects_str);
    if(selected_objects_str.length()>0)
    {
        std::stringstream ss(selected_objects_str);
        int m;
        while(ss >> m)
        {
            selected_objects.insert(m);
            //std::cout << "m=" << m << std::endl;
        }
    }

    std::string outdir = ".";
    get_parameter_json(root, "outdir", outdir);

    for(int q=0; q < xins.size(); q++)
    {
        std::string clusterimfile, gtimfile, p3dfile="track3d.txt";
        if(datafile.length()>0)
        {
            clusterimfile = "clusters.png";
        }
        else if(datafiles.size()>0)
        {
            QFileInfo qc(QString::fromStdString(datafiles[q]));
            clusterimfile = outdir + "/clusters_" + qc.baseName().toStdString() + ".png";
            std::cout << clusterimfile << std::endl;
            p3dfile = outdir + "/p3d_" + qc.baseName().toStdString() + ".txt";
        }
        else
        {
            clusterimfile = outdir + "/clusters_" + std::to_string(q) + ".png";
            gtimfile = outdir + "/groundtruth_" + std::to_string(q) + ".png";
            p3dfile = outdir + "/p3d_" + std::to_string(q) + ".txt";
        }

        int xdim = xins[q].size();


        auto ts = torch::from_blob(xins[q].data(),{1,xdim}, torch::kFloat).clone();
        ts = ts.unsqueeze(0).cuda();

        torch::Tensor out_mask;
        auto out = snet->forward_mask(ts, out_mask);

        out = out.squeeze(0);
        out_mask = out_mask.squeeze(0);

        std::vector<int> mapx, i2c_map;
        int kk;
        std::vector<std::list<int>> clts;
        cv::Mat CC;
        std::vector<int> mapnext;

        //const int m = twoway_consecutive_positions(snet, xin, mapx, mapnext, i2c_map, kk, clts, CC);
        const int m = find_consecutive_positions(out, out_mask, xins[q], mapx,mapnext, i2c_map, kk, clts, CC);


        visualize_track_clusters(xins[q], indim, mapx, i2c_map, kk, CC, labins[q], selected_objects, timestep, normimsize,
                                 clusterimfile, gtimfile, p3dfile );
    }
}

void validatesetnext2(QJsonObject root, int seed)
{
    std::string modelfilename = root["modelname"].toString().toStdString();

    int ntest = 2000;
    get_parameter_json(root, "numtestsamples", ntest);

    int batchsize = ntest;
    get_parameter_json(root, "batchsize", batchsize);
    
    double normimsize = 400;

    std::string metric_learning_method = "Semihard";
    get_parameter_json(root, "metric_learning", metric_learning_method);

    std::string netmodel = "TSetNext_140_12";
    get_parameter_json(root, "netmodel", netmodel);
    std::shared_ptr<TSetNext> snet = createTSetNext(netmodel);

    torch::load(snet, modelfilename);
    std::cout << "model loaded from " << modelfilename << std::endl;
    snet->eval();

    std::string datafile;
    get_parameter_json(root, "datafile", datafile);

    std::vector<float> xin;

    if(datafile.length()==0)
    {
        if(seed>=0) set_seed(seed);

        TrackSetOptions opt;
        get_parameter_json(root, "noise", opt.tssp.sx);
        opt.tssp.sy = opt.tssp.sx;
        get_parameter_json(root, "p_static", opt.tssp.p_static);
        get_parameter_json(root, "numtargets", opt.maxntracks);
        get_parameter_json(root, "maxocclength", opt.maxocclength);
        get_parameter_json(root, "vmax", opt.tssp.vxmax);
        opt.tssp.vymax = opt.tssp.vxmax;

        std::vector<std::vector<float>> xtest;
        std::vector<std::vector<float>> ytest_full;
        simul_trackset(ntest, xtest, ytest_full, opt);

        float test_err=0;
        float fp, fn;
        test_TSetNext(snet, batchsize, xtest, ytest_full, test_err, fp, fn, metric_learning_method);
        std::cout << "test error = " << test_err << " fn=" << fn << " fp=" << fp << std::endl;

        int sidx = 15;
        //std::cout << "        y= " << ytest[sidx] << std::endl;
        int ymax=-1;
        for(int i=0; i< ytest_full[sidx].size()/3; i++)
        {
            int y = ytest_full[sidx][3*i];
            if(y>ymax)
            {
                ymax = y;
            }
        }
        std::cout << ymax +1 << " groundtruth clusters\n";
        xin = xtest[sidx];
    }
    else
    {
        int nskip = 1;
        get_parameter_json(root, "nskip", nskip);
        std::ifstream fx(datafile, std::ifstream::in);

        if(fx.is_open())
        {
            int cnt = 0;
            while (! fx.eof())
            {
                float t, x, y;
                fx >> t;
                fx >> x;
                fx >> y;
                if(fx.good())
                {
                    if((cnt++ % nskip == 0))
                    {
                        xin.push_back(t);
                        xin.push_back(x);
                        xin.push_back(y);
                    }
                }
            }
            std::cout << xin.size() << " elemenst read\n";
            fx.close();
        }
    }

    std::set<int> selected_objects;
    std::string selected_objects_str;
    get_parameter_json(root, "selected_objects", selected_objects_str);
    if(selected_objects_str.length()>0)
    {
        std::stringstream ss(selected_objects_str);
        int m;
        while(ss >> m)
        {
            selected_objects.insert(m);
            //std::cout << "m=" << m << std::endl;
        }
    }

    int xdim = xin.size();
    auto ts = torch::from_blob(xin.data(),{1,xdim}, torch::kFloat).clone();
    ts = ts.unsqueeze(0).cuda();

    torch::Tensor out_mask;
    auto out = snet->forward_mask(ts, out_mask);

    out = out.squeeze(0);
    out_mask = out_mask.squeeze(0);

    std::vector<int> mapx, i2c_map;
    int kk;
    std::vector<std::list<int>> clts;
    cv::Mat CC;
    std::vector<int> mapnext;

    //const int m = twoway_consecutive_positions(snet, xin, mapx, mapnext, i2c_map, kk, clts, CC);
    const int m = find_consecutive_positions(out, out_mask, xin, mapx,mapnext, i2c_map, kk, clts, CC);

    //std::cout << "CC=\n" << CC << std::endl;
    //for(int j=0; j < CC.cols; j++)
    //{
    //    std::cout << j << ":" << std::setprecision(5) << (float)(CC.at<double>(23, j)) << ", ";
    //}
    //std::cout << std::endl;

    std::cout << kk << " sequences found" <<  std::endl;


    std::ofstream fobjects;
    if(selected_objects.size()>0)
    {
        fobjects = std::ofstream("selected_objects.txt");
    }

    float max_t = -1000;
    for (int i=0; i<m; i++)
    {
        int c = i2c_map[i];

        //std::cout << c << " ";
        //std::cout << "(" << xin[i*3]<< "," << xin[i*3+1] << "," << xin[i*3+2] << "," << out_access[i][0] << "," << out_access[i][1] <<")  ";
        float t = xin[mapx[i]*3];

        if(selected_objects.find(c) != selected_objects.end())
        {
            fobjects << std::setw(10) << t << " "<< std::setw(10) << xin[mapx[i]*3+1] << " " << std::setw(10) << xin[mapx[i]*3+2] << std::endl;
        }

        if(t > max_t)
        {
            max_t = t;
        }
    }
    if(selected_objects.size()>0)
    {
        fobjects.close();
    }
    //std::cout << std::endl;

    std::ofstream freverse = std::ofstream("reverse.txt");
    for (int i=0; i<m; i++)
    {
        float t = max_t - xin[mapx[i]*3];
        freverse << std::setw(10) << t  << " "<< std::setw(10) << xin[mapx[i]*3+1] << " " << std::setw(10) << xin[mapx[i]*3+2] << std::endl;
    }

    freverse.close();

    cv::Mat outim = cv::Mat::zeros(1200, 1200, CV_8UC3);

    std::ofstream fskipnext = std::ofstream("skipnext.txt");

    for(int c=0; c < kk; c++)
    {
        int R,G,B;
        getcolorcode64(c, R, G, B);
        std::cout << "sequence " << c << ": ";

        cv::Point p_old;
        int j_old;
        std::list<int>::iterator pt = clts[c].begin();
        int cnext = 0;
        for(; pt != clts[c].end() ; pt++ )
        {
            int j = *pt;
            int i = mapx[j];

            float t = xin[i*3];
            int x = normimsize + xin[i*3+1];
            int y = normimsize + xin[i*3+2];


            cv::Point p = cv::Point(x*400.0/normimsize, y*400.0/normimsize);
            cv::circle(outim, p, 5, cv::Scalar(R,G,B), -1);

            if(cnext==0)
            {
                fskipnext << std::setw(10) << t << " "<< std::setw(10) << xin[i*3+1] << " " << std::setw(10) << xin[i*3+2] << std::endl;
            }

            if(cnext++==1)
            {
                cnext = 0;
            }


            //std::cout << "(" << t << ", " << x - normimsize << ", " << y - normimsize << "," << out_access[i][0] << "," << out_access[i][1] << ") ";
            //std::cout << "(" << t << ", " << x - normimsize << ", " << y - normimsize << ") ";

            if(pt != clts[c].begin() )
            {
                cv::line(outim, p_old, p, cv::Scalar(R,G,B));
                std::cout << "(" << t << ", " << x - normimsize << "," << y - normimsize << ", " << CC.at<double>(j_old,j) << ") ";
            }
            else
            {
                std::cout << "(" << t << ", " << x - normimsize << ", " << y - normimsize << ") ";
                double fontScale = 1;
                std::stringstream ss;
                ss << c ;
                cv::putText(outim,ss.str(),cv::Point(x, y-8),cv::FONT_HERSHEY_PLAIN,fontScale,cv::Scalar(R,G,B), 1);
            }
            p_old = p;
            j_old = j;
        }

        std::cout << std::endl;
    }

    fskipnext.close();


//    for(int i=0; i<m; i++)
//    {
//        int c = i2c_map[i];
//        int idx = mapx[i];
//        int x = normimsize + xin[idx*3+1];
//        int y = normimsize + xin[idx*3+2];

//        int R,G,B;
//        getcolorcode64(c, R, G, B);
//        cv::circle(outim, cv::Point(x,y), 5, cv::Scalar(R,G,B), -1);
//    }

    cv::imwrite("clusters.png", outim);
}