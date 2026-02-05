#include "validate_tsetnet.h"
#include "json_utils.h"
#include "trackvisualizer.h"
#include <QDir>
#include <QJsonArray>
#include <QJsonDocument>
#include "tracksetsim.h"
#include "kmedoid.h"
#include "kmeansclst.h"
#include "stoer_wagner.h"
#include "fiedler_cut.h"

void multi_tsetnet(std::vector<std::shared_ptr<TSetNet>> snets, std::vector<float>& xin, std::vector<int>& mapx, cv::Mat& dys_ensmbl,
                   std::string metric_learning_method, float _rmax=0.5)
{
    int ns = snets.size();
    auto ts = torch::from_blob(xin.data(),{1,xin.size()}, torch::kFloat).clone();
    auto xtns = ts.unsqueeze(0).cuda();
    //std::cout << "xtns size=" << xtns.sizes() << std::endl;

    mapx.clear();

    for(int q=0; q<ns; q++)
    {
        torch::Tensor out_mask;
        auto out = snets[q]->forward_mask(xtns, out_mask);

        torch::Tensor out_dist;
        if(metric_learning_method == "Naive")
        {
            out_dist = 2*torch::sigmoid(torch::cdist(out, out)) - 1;  //pair-wise distances
        }
        else
        {
            out_dist = torch::cdist(out, out).clamp(0);
        }

        out_dist = out_dist.squeeze(0).cpu();
        auto dist_access = out_dist.accessor<float,2>();

        if(q==0)
        {
            out_mask = out_mask.squeeze(0).to(torch::kFloat).cpu();

            for (int j=0; j<out_mask.numel(); j++)
            {
                //collect the valid entries
                if(out_mask[j].item<float>()==0)
                {
                    mapx.push_back(j);
                }
            }
            //std::cout << "mapx=" << mapx << std::endl;
        }

        //clustering using output distances
        const int s = mapx.size();

        if(s==0) continue;

        if(q==0)
        {
            dys_ensmbl = cv::Mat::zeros(s, s, CV_64F);
        }

        cv::Mat dys(s, s, CV_64F);

        for (int j=0; j< s; j++)
        {
            dys.at<double>(j,j) = 0;
            for(int k =j+1; k<s; k++)
            {
                if(xin[mapx[j]*3] == xin[mapx[k]*3])
                {
                    dys.at<double>(j,k) = dys.at<double>(k,j) = 2;
                }
                else
                {
                    dys.at<double>(j,k) = dys.at<double>(k,j) = 0.5*(dist_access[mapx[j]][mapx[k]] + dist_access[mapx[k]][mapx[j]]);
                }
            }
        }

//        std::vector<int> i2c_map, m2o;
//        int kk = s;
//        double rmax = _rmax;
//        kmedoid(dys, i2c_map, kk, m2o, rmax);

        //std::cout << "i2c_map sub=" << i2c_map << std::endl;

//        for (int j=0; j< s; j++)
//        {
//            int c_j =  i2c_map[j];
//            for(int k =j+1; k<s; k++)
//            {
//                int c_k = i2c_map[k];
//                if(c_j != c_k )
//                {
//                    dys_ensmbl.at<double>(j,k)++;
//                    dys_ensmbl.at<double>(k,j)++;
//                }
//            }
//        }

        for (int j=0; j< s; j++)
        {
            for(int k =0; k<s; k++)
            {
                dys_ensmbl.at<double>(j,k) += (dys.at<double>(j,k) > 0.5);
            }
        }
    }

    const int s = mapx.size();
    for (int j=0; j< s; j++)
    {
        for(int k =0; k<s; k++)
        {
            dys_ensmbl.at<double>(j,k) /= ns;
        }
    }

}

void test_tsetnet_km_ensemble(std::vector<std::shared_ptr<TSetNet>> snets, std::vector<std::vector<float>>& xtest, std::vector<std::vector<float>>& ytest_full,
                           float& err, float& fp, float& fn, std::string metric_learning_method, float _rmax=0.5)
{
    //torch::NoGradGuard no_grad;
    int ns = snets.size();
    for(int q=0; q<ns; q++) snets[q]->eval();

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

    int ntest = ytest.size();

    err = 0;
    fn = fp =0;
    int nc = 0;

    //int nd = -1;

    for(int n0 = 0; n0 < ntest; n0 ++)
    {
        std::vector<int> mapx;
        cv::Mat dys_ensmbl;

        multi_tsetnet(snets, xtest[n0], mapx, dys_ensmbl, metric_learning_method);

        const int s = mapx.size();

        if(s==0) continue;

        //std::cout << "n0=" << n0 << " s=" << s << std::endl;

        //std::cout << "dys_ensmbl=" << dys_ensmbl << std::endl;

        std::vector<int> i2c_map, m2o;
        int kk = s;
        double rmax = 0.5;
        //kmedoid(dys_ensmbl, i2c_map, kk, m2o, rmax);

        stoer_wagner(dys_ensmbl, i2c_map, kk, rmax, 0.7);

        //std::cout << "\ni2c_map=" << i2c_map << std::endl;

        for (int j=0; j< s; j++)
        {
            int c_j =  i2c_map[j];
            for(int k =j+1; k<s; k++)
            {
                int c_k = i2c_map[k];
                if(c_j == c_k && ytest[n0][mapx[j]] != ytest[n0][mapx[k]])
                {
                    err++;
                    fp++;
                }
                else if(c_j != c_k && ytest[n0][mapx[j]] == ytest[n0][mapx[k]])
                {
                    err++;
                    fn++;
                }
                nc++;
            }
        }

        //if(n0==nd) exit(0);
    }

    err = 100.0*err/nc;
    fn = 100.0*fn/nc;
    fp = 100.0*fp/nc;
}

void validatetracksetnet_ensemble(QJsonObject root, int seed)
{
    int ntest = 2000;
    get_parameter_json(root, "numtestsamples", ntest);

    int batchsize = ntest;
    get_parameter_json(root, "batchsize", batchsize);
    
    double timestep = 10;
    double normimsize = 400;

    std::string metric_learning_method = "Naive";
    get_parameter_json(root, "metric_learning", metric_learning_method);

    std::vector<std::shared_ptr<TSetNet>> snets;
    if(!root["ensemble"].isNull())
    {
        QJsonArray qarr = root["ensemble"].toArray();

        foreach (const QJsonValue & f, qarr)
        {
            QJsonObject qo = f.toObject();
            std::string netmodel = qo["netmodel"].toString().toStdString();
            std::shared_ptr<TSetNet> snet = createTSetNet(netmodel, root);
            std::string modelfilename = qo["modelname"].toString().toStdString();
            torch::load(snet, modelfilename);
            std::cout << "model loaded from " << modelfilename << std::endl;
            snet->eval();
            snets.push_back(snet);
        }
    }
    const int indim = snets[0]->input_dim();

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
        get_parameter_json(root, "p_difclt", opt.tssp.p_difficult);

        std::vector<std::vector<float>> xtest;
        std::vector<std::vector<float>> ytest_full;
        simul_trackset(ntest, xtest, ytest_full, opt);

        float test_err=0;
        float fp, fn;
        test_tsetnet_km_ensemble(snets, xtest, ytest_full, test_err, fp, fn, metric_learning_method);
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

    for(int q=0; q< xins.size(); q++)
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

        std::vector<int> mapx;
        cv::Mat dys;
        multi_tsetnet(snets, xins[q], mapx, dys, metric_learning_method);
        //std::cout << "dys=\n" << dys << std::endl;


        const int m = mapx.size();
        std::cout << "m=" << m << std::endl;

        std::vector<int> i2c_map, m2o;
        int kk = m;
        double rmax = 0.5;
        get_parameter_json(root, "rmax", rmax);
        double dmax = 0.7;
        get_parameter_json(root, "dmax", dmax);

        std::string clustering_algo = "stoer_wagner";
        get_parameter_json(root, "clustering_algo", clustering_algo);

        if(clustering_algo == "stoer_wagner")
        {
            stoer_wagner(dys, i2c_map, kk, rmax, dmax);
        }
        else if(clustering_algo == "fiedler")
        {
            fiedler_cut(dys, i2c_map, kk, rmax,-1,1);
        }
        else
        {
            kmedoid(dys, i2c_map, kk, m2o, rmax);
        }

        visualize_track_clusters(xins[q], indim, mapx, i2c_map, kk, dys, labins[q], selected_objects, timestep, normimsize,
                                 clusterimfile, gtimfile,  p3dfile);
    }
}