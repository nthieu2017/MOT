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
#include "average_precision.h"
#include "perfeval.h"

at::Tensor get_distance_from_netoutput(at::Tensor out, std::string metric_learning_method)
{
    at::Tensor out_dist;
    if(metric_learning_method == "Naive")
    {
        out_dist = 2*torch::sigmoid(torch::cdist(out, out)) - 1;  //pair-wise distances
    }        
    else
    {
        out_dist = torch::cdist(out, out).clamp(0);
    }
 
    return out_dist;
}

void update_mAP(cv::Mat dismat, std::vector<float>& ytest, std::vector<int>& mapx, double& ap, int& perfct, int& nap)
{
    int s = dismat.cols;

    //compute average precision
    std::vector<int> gty(s);
    for (int j=0; j< s; j++)
    {
        gty[j] = ytest[mapx[j]];
    }

    std::vector<int> sort_idx(s);
    for (int j=0; j< s; j++)
    {
        //sorting distances in each row
        for(int k =0; k<s; k++)
        {
            sort_idx[k] = k;
        }

        if (dismat.type() == CV_32F)
        {
            std::sort(sort_idx.begin(), sort_idx.end(),
                  [&dismat, &j](size_t k1, size_t k2){ return dismat.at<float>(j,k1) < dismat.at<float>(j,k2);});
        }
        else
        {
            std::sort(sort_idx.begin(), sort_idx.end(),
                  [&dismat, &j](size_t k1, size_t k2){ return dismat.at<double>(j,k1) < dismat.at<double>(j,k2);});
        }

        //for(int k =0; k<s; k++) std::cout << dismat.at<float>(j,sort_idx[k]) << " ";
        //std::cout << std::endl;
        //std::cout << std::endl;
        //for(int k =0; k<s; k++) std::cout << ytest[n0 + i][mapx[sort_idx[k]]] << " ";
        //std::cout << std::endl;
        int myc = ytest[mapx[j]];

        double m_ap = computeAP(gty, sort_idx, myc);

        //std::cout << "m_ap=" << m_ap << std::endl;

        if (m_ap==1)
        {
            perfct++;              //counting the number of perfectly ordered points
        }

        ap += m_ap;
    }

    nap += s;
}

//evaluates model performance in kmedoid clustering
void test_tsetnet_km(std::shared_ptr<TSetNet> snet, int batchsize, std::vector<std::vector<float>>& xtest, std::vector<std::vector<float>>& ytest_full,
                     float& err, float& fp, float& fn, float& ap, float& perfct, float& successrate, 
                     std::vector<int>& sort_idx, std::string metric_learning_method, std::string clustering_method, float _rmax=0.5)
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

    //std::cout << "xdim=" << xdim << std::endl;


    long int Nerr = 0;
    long int Nfn = 0;
    long int Nfp =0;
    long int nc = 0;

    double sap = 0;
    int nperfct = 0;                        //count of perfect ordered points
    int nap = 0;

    int nsuccess = 0;                       //count of success scenes
    int nscenes = 0;

    int np1 = -1;
    std::vector<int> loc_errs;
    sort_idx.clear();
    for(int n0 = 0; n0 < ntest; n0 += batchsize)
    {
        int np = 100*n0/ntest;
        if(np > np1)
        {
            std::cout << np << "%.. done";
            std::cout << "\r" << std::flush;
            np1 = np ;
        }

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
        auto out = snet->forward_mask(xtns, out_mask);

        torch::Tensor out_dist;

        if(metric_learning_method == "Naive")
        {
            out_dist = 2*torch::sigmoid(torch::cdist(out, out)) - 1;  //pair-wise distances
        }
        else
        {
            out_dist = torch::cdist(out, out).clamp(0);
        }

        out_dist = out_dist.cpu();
        out_mask = out_mask.to(torch::kFloat).cpu();

        auto dist_access = out_dist.accessor<float,3>();
        auto mask_access = out_mask.accessor<float,2>();

        for(int i=0; i< m; i++)
        {
            //i-th track set
            int ydim = ytest[n0 + i].size();
            std::vector<int> mapx;
            for (int j=0; j<ydim; j++)
            {
                //collect the valid entries
                if(mask_access[i][j]==0)
                {
                    mapx.push_back(j);
                }
            }

            //clustering using output distances
            const int s = mapx.size();

            if(s==0) continue;

            cv::Mat dys(s, s, CV_64F);

            for (int j=0; j< s; j++)
            {
                dys.at<double>(j,j) = 0;
                for(int k =j+1; k<s; k++)
                {
                    dys.at<double>(j,k) = dys.at<double>(k,j) = 0.5*(dist_access[i][mapx[j]][mapx[k]] + dist_access[i][mapx[k]][mapx[j]]);
                }
            }

            std::vector<int> i2c_map, m2o;
            int kk = s;
            double rmax = _rmax < 0 ? snet->thr().item<float>() : _rmax;

            if(clustering_method == "fiedler")
            {
                fiedler_cut(dys, i2c_map, kk, rmax,-1,1);
            }
            else
            {
                kmedoid(dys, i2c_map, kk, m2o, rmax);
            }

            int local_err = 0;

            //classification error
            for (int j=0; j< s; j++)
            {
                int c_j =  i2c_map[j];
                for(int k =j+1; k<s; k++)
                {
                    int c_k = i2c_map[k];
                    if(c_j == c_k && ytest[n0 + i][mapx[j]] != ytest[n0 + i][mapx[k]])
                    {
                        Nerr++;
                        Nfp++;
                        local_err++;
                    }
                    else if(c_j != c_k && ytest[n0 + i][mapx[j]] == ytest[n0 + i][mapx[k]])
                    {
                        Nerr++;
                        Nfn++;
                        local_err++;
                    }
                    nc++;
                }
            }
            
            loc_errs.push_back(local_err);
            sort_idx.push_back(n0+i);

            if(local_err==0)
            {
                nsuccess++;
            }
            nscenes++;

            //compute average precision
            update_mAP(dys, ytest[n0 + i], mapx, sap, nperfct, nap);
        }
    }
    std::cout <<  "100%.. done\n";
    
    std::sort(sort_idx.begin(), sort_idx.end(),
                  [&loc_errs](size_t k1, size_t k2){ return loc_errs[k1] > loc_errs[k2];});
    //for(int i=0; i< 20; i++) std::cout << loc_errs[sort_idx[i]] << " ";
    //std::cout << std::endl;

    err = 100.0*Nerr/nc;
    fn = 100.0*Nfn/nc;
    fp = 100.0*Nfp/nc;

    ap = 100.0*sap/nap;
    perfct = 100.0*nperfct/nap;
    //std::cout << "perfct=" << perfct << std::endl;
    successrate = 100.0*nsuccess/nscenes;
    //std::cout << "successrate=" << successrate << std::endl;
}

cv::Mat draw_track_clusters(std::vector<std::vector<int>> cluster_member_idx, std::vector<float>& xin, const int indim, cv::Mat dys, std::map<int,int>& mapx_inv,
                            double normimsize, std::string track3dfile="track3d.txt")
{
    int kk = cluster_member_idx.size();

    //std::cout << "clusters:\n";
    cv::Mat outim = cv::Mat::zeros(1200, 1200, CV_8UC3);

    std::ofstream f3d(track3dfile, std::ofstream::out);

    for(int c=0; c < kk; c++)
    {
        int R,G,B;
        getcolorcode64(c, R, G, B);
        //std::cout << "cluster " << c << ": ";

        cv::Point p_old;
        int i_old;
        for(int j=0; j< cluster_member_idx[c].size(); j++ )
        {
            int i = cluster_member_idx[c][j];

            float t = xin[i*indim];
            float x = normimsize + xin[i*indim+1];
            float y = normimsize + xin[i*indim+2];

            f3d << t << " " << x  << " " << y  << " " << B << " " << G << " " << R << " " << c << std::endl;

            cv::Point p = cv::Point(x*400.0/normimsize, y*400.0/normimsize);            
            cv::circle(outim, p, 5, cv::Scalar(R,G,B), -1);

            //std::cout << "x=" << x << " y=" << y << " t=" << t << std::endl;

            //std::cout << "(" << t << ", " << x - normimsize << ", " << y - normimsize << "," << out_access[i][0] << "," << out_access[i][1] << ") ";
            //std::cout << "(" << t << ", " << x - normimsize << ", " << y - normimsize << ") ";

            if(j !=0 )
            {
                cv::line(outim, p_old, p, cv::Scalar(R,G,B));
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

    f3d.close();

    return outim;
}

cv::Mat draw_gttrack_clusters(std::vector<float>& xin, const int indim, std::vector<int> labin, double normimsize)
{
    int gt_ntrk = -1;

    for(auto & c : labin)
    {
        if(c > gt_ntrk)
        {
            gt_ntrk  = c;
        }
    }
    gt_ntrk++;

    std::vector<std::vector<int>> gt_cluster_member_idx(gt_ntrk);

    int n = xin.size()/indim;
    for (int i=0; i<n; i++)
    {
        int c = labin[i];
        if(c >=0)
        {
            gt_cluster_member_idx[c].push_back(i);       //cv::Point2f(out_access[i][0], out_access[i][1]);
        }
    }

    for(int c=0; c < gt_ntrk; c++)
    {
        std::sort(gt_cluster_member_idx[c].begin(), gt_cluster_member_idx[c].end(),
                  [&xin, &indim](size_t i1, size_t i2) {return xin[i1*indim] < xin[i2*indim];});
    }

    cv::Mat gtim = cv::Mat::zeros(1200, 1200, CV_8UC3);

    for(int c=0; c < gt_ntrk; c++)
    {
        int R,G,B;
        getcolorcode64(c, R, G, B);


        cv::Point p_old;

        for(int j=0; j<gt_cluster_member_idx[c].size(); j++ )
        {
            int i = gt_cluster_member_idx[c][j];

            float x = normimsize + xin[i*indim+1];
            float y = normimsize + xin[i*indim+2];


            cv::Point p = cv::Point(x*400.0/normimsize, y*400.0/normimsize);
            cv::circle(gtim, p, 5, cv::Scalar(R,G,B), -1);

            if(j !=0 )
            {
                cv::line(gtim, p_old, p, cv::Scalar(R,G,B));
            }
            else
            {
                double fontScale = 1;
                std::stringstream ss;
                ss << c ;
                cv::putText(gtim,ss.str(),cv::Point(p.x, p.y-8),cv::FONT_HERSHEY_PLAIN,fontScale,cv::Scalar(R,G,B), 1);
            }
            p_old = p;
        }

    }

    return gtim;
}

void visualize_track_clusters(std::vector<float>& xin, const int indim, std::vector<int> mapx, std::vector<int> i2c_map, int n_clusters,
                              cv::Mat dys, std::vector<int> labin, std::set<int>& selected_objects, double timestep, double normimsize,
                              std::string cluterimfile, std::string gtimfile, std::string plot3dfile, std::string distfile)
{
    std::cout << n_clusters << " centers found" <<  std::endl;
    std::vector<std::vector<int>> cluster_member_idx(n_clusters);

    //std::cout << "out labels: ";

    std::ofstream fobjects;
    if(selected_objects.size()>0)
    {
        fobjects = std::ofstream("selected_objects.txt");
    }

    float tmin = 1000000000;
    float tmax=-tmin;
    std::map<int,int> mapx_inv;
    for (int k=0; k<mapx.size(); k++)
    {
        int i = mapx[k];
        mapx_inv[i] = k;

        int c = i2c_map[k];

        //std::cout << c << " ";
        //std::cout << "(" << xin[i*3]<< "," << xin[i*3+1] << "," << xin[i*3+2] << "," << out_access[i][0] << "," << out_access[i][1] <<")  ";
        float t = xin[i*indim];

        if(t < tmin)
        {
            tmin = t;
        }

        if(t > tmax)
        {
            tmax = t;
        }


        if(selected_objects.find(c) != selected_objects.end())
        {
            fobjects << std::setw(10) << t*10/timestep << " "<< std::setw(10) << xin[i*indim+1]*400/normimsize << " " << std::setw(10) << xin[i*indim+2]*400/normimsize << std::endl;
        }

        cluster_member_idx[c].push_back(i);       //cv::Point2f(out_access[i][0], out_access[i][1]);
    }

    if(selected_objects.size()>0)
    {
        fobjects.close();
    }
    //std::cout << std::endl;

    //sorting members in a cluster by time
    for(int c=0; c < n_clusters; c++)
    {
        std::sort(cluster_member_idx[c].begin(), cluster_member_idx[c].end(),
                  [&xin, &indim](size_t i1, size_t i2) {return xin[i1*indim] < xin[i2*indim];});
    }

    cv::Mat outim = draw_track_clusters(cluster_member_idx, xin, indim, dys, mapx_inv, normimsize, plot3dfile);

    std::stringstream ss;
    ss << mapx.size() << " data points, " << n_clusters << "clusters, time:[" << tmin <<"," << tmax << "]";
    float fontScale = 2;
    cv::putText(outim,ss.str(),cv::Point(50, 40),cv::FONT_HERSHEY_PLAIN,fontScale,cv::Scalar(0,255,0), 1);

    cv::imwrite(cluterimfile, outim);


    if(labin.size()>0)
    {
        cv::Mat gtim = draw_gttrack_clusters(xin, indim, labin, normimsize);

        cv::imwrite(gtimfile, gtim);
    }

    //output distance for visualization with multidimensional scaling
    if (!dys.empty())
    {
        std::ofstream fdist(distfile, std::ofstream::out);

        int m = dys.cols;
        for(int i=0; i < m; i++)
        {
            int c = i2c_map[i];
            int R,G,B;
            getcolorcode64(c, R, G, B);

            fdist << B << " " << G << " " << R << " ";
            for(int j=0; j< m; j++ )
            {
                fdist << dys.at<double>(i, j) << " ";
            }
            fdist << std::endl;
        }

        fdist.close();
    }
}

void visualize_embeds(cv::Mat xembed, std::vector<int> i2c_map, std::string embedfile)
{
     //output embedings
    if(!xembed.empty())
    {
        std::ofstream fembd(embedfile, std::ofstream::out);
        int m = xembed.rows;
        for(int i=0; i < m; i++)
        {
            int c = i2c_map[i];
            int R,G,B;
            getcolorcode64(c, R, G, B);

            fembd << B << " " << G << " " << R << " ";
            for(int j=0; j< xembed.cols; j++ )
            {
                fembd << xembed.at<double>(i, j) << " ";
            }
            fembd << std::endl;
        }
        fembd.close();
    }
}

void visualize_track_clusters_on_im(std::vector<float>& xin, const int indim, std::vector<std::vector<float>>& truthpos, 
                                    std::vector<int> mapx, std::vector<int> i2c_map, 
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
            
            tvis.drawtrack(trks[c], im);
        }
        std::stringstream outfile;
        outfile << outdir << "/" << "f" << std::setfill('0') << std::setw(5) << int(f) << ".jpg";
        std::cout << outfile.str() << "\r" << std::flush;
        cv::imwrite(outfile.str(), im);
    }
    std::cout << std::endl;
}

// compute the affinity matrix between tokens in an input track-data sequence
// input:
//       x_input: vector of concatenated token data
//       dysmax: initial minimum for the output max distance value
// returned:
//       dys: affinity matrix
//       dysmax: set value for max distance (if update_dysmax==true)
//       distances between tokens in the frame will be set to dysmax +0.2
void compute_affinity(std::shared_ptr<TSetNet> snet, std::vector<float>& x_input, cv::Mat& dys, cv::Mat& xembed, 
                    int max_data_length, std::string metric_learning_method, float& dysmax, bool update_dysmax,
                     bool return_xembed, float w_step, float w_minoverlap)
{
    int indim = snet->input_dim();
    int m = x_input.size() / indim;
    
    if(m < max_data_length)
    {
        auto ts = torch::from_blob(x_input.data(),{1,x_input.size()}, torch::kFloat).clone();
        ts = ts.unsqueeze(0).cuda();

        torch::Tensor out_mask;
        auto out = snet->forward_mask(ts, out_mask);
        torch::Tensor out_dist = get_distance_from_netoutput(out, metric_learning_method);        

        if(update_dysmax)
        {
            float realdysmax = out_dist.max().item<float>();
            //std::cout << "dysmax=" << dysmax << std::endl;
            if(dysmax < realdysmax) dysmax = realdysmax;
        }

        out = out.squeeze(0).cpu();
        out_mask = out_mask.squeeze(0).cpu();
        out_dist = out_dist.squeeze(0).cpu();

        //std::cout << "out size=" << out.sizes() << std::endl;
        //std::cout << "out_dist size=" << out_dist.sizes() << std::endl;
        //std::cout << "mask size=" << out_mask.sizes() << std::endl;
        //std::cout << "mask=" << out_mask.view({1,-1}) << std::endl;

        //get proximity matrix
        auto dist_access = out_dist.accessor<float,2>();

        //clustering                        
        dys = cv::Mat(m, m, CV_64F);

        for (int i=0; i< m; i++)
        {
            dys.at<double>(i,i) = 0;
            for(int j=i+1; j<m; j++)
            {
                if(x_input[i*indim] == x_input[j*indim])
                {
                    dys.at<double>(i,j) = dys.at<double>(j,i) = dysmax + 0.2;
                }
                else
                {
                    dys.at<double>(i,j) = dys.at<double>(j,i) = 0.5*(dist_access[i][j] + dist_access[j][i]);
                }

                //std::cout << "(" << xin[mapx[i]*3] <<"," << xin[mapx[i]*3+1] << "," << xin[mapx[i]*3+2] << ") -> (" <<  xin[mapx[j]*3] <<"," << xin[mapx[j]*3+1] << "," << xin[mapx[j]*3+2] << ") :"
                //          << dys.at<double>(i,j) << std::endl;
            }
        }

        //output embeddings (for visualization)
        if(return_xembed)
        {
            auto out_access = out.accessor<float,2>();
            xembed = cv::Mat (m, out.size(1), CV_64F);
            for (int i=0; i< m; i++)
            {
                //double s=0;
                for(int j=0; j<out.size(1); j++)
                {
                    xembed.at<double>(i,j) = out_access[i][j];
                    //s += xembed.at<double>(i,j)*xembed.at<double>(i,j);
                }
                //std::cout << "s2=" << s << std::endl;
            }    
        }
    }
    else
    {
        //break the input into shorter sequences
        
        //determin the data ranges
        float xmin, xmax, ymin, ymax;
        for(int i=0; i<m; i++)
        {
            float x = x_input[i*indim + 1];
            float y = x_input[i*indim + 2];
            
            if(i>0)
            {
                if(x < xmin) xmin = x;
                if(x > xmax) xmax = x;
                if(y < ymin) ymin = y;
                if(y > ymax) ymax = y;
            }
            else
            {
                xmin = x; xmax = x;
                ymin = y; ymax = y;
            }
        }
        
        //compute a set of spatial windows
        //float step = 0.6;
        //float minoverlap = 0.2;
        
        //(n-1)*(step -overlap) + step = 1
        //n >= (1 - minoverlap)/(step - minoverlap)
        int ns = (1.0 - w_minoverlap)/(w_step - w_minoverlap) + 0.001;        
        float overlap = (ns*w_step - 1.0)/(ns - 1.0);
        std::vector<float> start_pos;
        for (int i=0; i < ns; i++)
        {
            start_pos.push_back(i*(w_step - overlap));
        }
    
        std::vector<std::vector<float>> x_subs(ns*ns);
        std::vector<std::vector<int>> sub2org(ns*ns);
        //create overlapping sub sequences
        for (int nx = 0; nx < ns; nx++)
        {
            for (int ny = 0; ny < ns; ny++)
            {
                int nxy = ny*ns + nx;
                for(int i=0; i<m; i++)
                {
                    float x = (x_input[i*indim + 1] - xmin)/(xmax - xmin);
                    float y = (x_input[i*indim + 2] - ymin)/(ymax - ymin);

                    if(x>= start_pos[nx] && x <start_pos[nx] + w_step && y>= start_pos[ny] && y <start_pos[ny] + w_step)
                    {
                        sub2org[nxy].push_back(i);
                        for(int j = 0; j < indim; j++)
                        {
                            x_subs[nxy].push_back(x_input[i*indim + j]);
                        }
                    }
                }
            }
        }
        //std::cout << "nsub=" << ns << std::endl;
        
        dys = cv::Mat::zeros(m, m, CV_64F);
        cv::Mat dyscnt = cv::Mat::zeros(m, m, CV_8U);
        
        //comput affinity for each subset
        for(int k=0; k< x_subs.size(); k++)
        {
            int m_sub = x_subs[k].size() / indim;
            std::cout << "k=" << k << " m_sub=" << m_sub << std::endl;
            if (m_sub <2) continue;
            
            auto ts = torch::from_blob(x_subs[k].data(),{1,x_subs[k].size()}, torch::kFloat).clone();
            ts = ts.unsqueeze(0).cuda();

            torch::Tensor out_mask;
            auto out = snet->forward_mask(ts, out_mask);
            torch::Tensor out_dist = get_distance_from_netoutput(out, metric_learning_method); 
            
            if(update_dysmax)
            {
                if(dysmax < out_dist.max().item<float>()) dysmax = out_dist.max().item<float>();
                //std::cout << "dysmax=" << dysmax << std::endl;
            }
            
            out = out.squeeze(0).cpu();
            out_mask = out_mask.squeeze(0).cpu();
            out_dist = out_dist.squeeze(0).cpu();            

            //get proximity matrix
            auto dist_access = out_dist.accessor<float,2>();
            
            for (int i=0; i< m_sub; i++)
            {
                int gi = sub2org[k][i];
                for (int j=i+1; j< m_sub; j++)
                {
                    int gj = sub2org[k][j];
                    dys.at<double>(gi,gj) += 0.5*(dist_access[i][j] + dist_access[j][i]);
                    dys.at<double>(gj,gi) = dys.at<double>(gi,gj);
                    
                    dyscnt.at<uchar>(gi,gj) ++;
                    dyscnt.at<uchar>(gj,gi) = dyscnt.at<uchar>(gi,gj);
                }
            }
        }
        
        //averaging
        for (int i=0; i< m; i++)
        {
            dys.at<double>(i,i) = 0;
            for(int j=i+1; j<m; j++)
            {
                if(x_input[i*indim] == x_input[j*indim])
                {
                    dys.at<double>(i,j) = dys.at<double>(j,i) = dysmax + 0.2;
                }
                else if(dyscnt.at<uchar>(i,j) > 0)
                {
                    dys.at<double>(i,j) /= dyscnt.at<uchar>(i,j);
                    dys.at<double>(j,i) = dys.at<double>(i,j);
                }
                else
                {
                    dys.at<double>(i,j) = dys.at<double>(j,i) = dysmax;
                }
            }
        }                
        
    }
}

void thresholded_clusters(cv::Mat dys, const std::vector<float>& tmstmps, std::vector<int>& i2c_map, 
                          int &kk,  double thr, bool allow_timeconflict=false)
{    
    int m = dys.cols;
    
    i2c_map.resize(m, -1);
    
    std::map<double, std::list<std::pair<int, int> > > dys2pairs;
    
    std::vector<int> clabs(m, -1);
    std::vector< std::vector<int> > cluster_members;
    std::vector< std::set<float> > cluster_times;
    
    for (int i=0; i< m; i++)
    {
        for(int j=i+1; j<m; j++)
        {
            double d = dys.at<double>(i,j);
            if(d<thr)
            {
                if (dys2pairs.find(d) == dys2pairs.end())
                {
                    dys2pairs[d] = std::list<std::pair<int, int>>();
                }

                dys2pairs[d].push_back(std::pair<int, int>(i, j));
            }
        }
    }
    
    std::map<double, std::list<std::pair<int, int> > >::iterator bt = dys2pairs.begin();
    
    for(;bt != dys2pairs.end(); bt++)
    {
        //std::cout << bt->first << ":";        
        
        for(auto& p : bt->second)
        {
            int i = p.first;
            int j = p.second;
            //std::cout << "(" << i << "," << j << ") ";        
        
            if(clabs[i]<0 && clabs[j]<0)
            {
                //new cluster
                int c = cluster_members.size();
                clabs[i] = clabs[j] = c;
                cluster_members.push_back(std::vector<int>());
                cluster_times.push_back(std::set<float>());
                cluster_members[c].push_back(i);
                cluster_members[c].push_back(j);
                cluster_times[c].insert(tmstmps[i]);
                cluster_times[c].insert(tmstmps[j]);
            }
            else if(clabs[i]>=0 && clabs[j]<0)
            {
                //add j to the cluster of i
                int c = clabs[i];
                clabs[j] = c;
                cluster_members[c].push_back(j);
                cluster_times[c].insert(tmstmps[j]);
            }
            else if(clabs[i]<0 && clabs[j]>=0)
            {
                int c = clabs[j];
                clabs[i] = c;
                cluster_members[c].push_back(i);
                cluster_times[c].insert(tmstmps[i]);
            }
            else
            {
                //clabs[i]>=0 && clabs[j]>=0
                int c1 = clabs[i];
                int c2 = clabs[j];

                //check time overlap between the two clusters
                bool timeoverlap = false;
                for(auto &t : cluster_times[c1])
                {
                    if(cluster_times[c2].find(t) != cluster_times[c2].end())
                    {
                        timeoverlap = true;
                        break;
                    }
                }

                if(!timeoverlap)
                {
                    //merge the two clusters
                    //std::cout << "merge " << c1 << " <- " << c2 << std::endl;
                    for(auto &q : cluster_members[c2])
                    {
                        cluster_members[c1].push_back(q);
                        clabs[q] = c1;                    
                    }
                    for(auto &t : cluster_times[c2])
                    {
                        cluster_times[c1].insert(t);
                    }
                    cluster_members[c2].clear();
                    cluster_times[c2].clear();                
                }
            }
        }
        //std::cout << std::endl;
    }
    
    kk = 0;
    for(auto& cm: cluster_members)
    {
        if (cm.size()>0)
        {
            for(auto & i : cm)
            {
                i2c_map[i] = kk;
            }
            kk ++;
        }
    }
    
    for (int i=0; i< m; i++)
    {
        //unassigned objects form individual clusters
        if(i2c_map[i]<0)
        {
            //std::cout << "e" << i << ":" << i2c_map[i] << std::endl;
            i2c_map[i] = kk;
            kk++;
        }
    }
    
    //std::cout << kk << " clusters\n";
    //std::cout << "i2c_map:\n" << i2c_map << std::endl;            
    
}

void cluster_embedings(std::shared_ptr<TSetNet> snet, std::vector<float>& xin, std::vector<int>& mapx, 
                       std::vector<std::vector<size_t>>& clusters_accepted, std::vector<int>& i2c_map_final, bool hier_clustering, 
                       double rmax, bool allow_timeconflict,
                      std::string clustering_algo, int maxnumclusters, int max_data_length, 
                       std::string metric_learning_method, float dysmax, bool return_xembed, cv::Mat& dys0, cv::Mat& xembed0)
{
    clusters_accepted.clear();
    const int indim = snet->input_dim();
    if(mapx.empty())
    {
        for(int i=0; i< xin.size()/indim; i++) mapx.push_back(i);
    }
    
    const int nx = mapx.size();
    
    if(clustering_algo == "threshold")
    {
        hier_clustering = false;
    }
    
    //hierarchical clustering
    std::list<std::vector<size_t>> queu;

    std::vector<size_t> start_idx;
    for(int i=0; i< nx; i++) start_idx.push_back(i);

    queu.push_back(start_idx);        

    while(!queu.empty())
    {
        std::vector<size_t> current_idx = queu.front();
        queu.pop_front();

        const int m = current_idx.size();
        bool first_loop = m == nx;

        if(current_idx.size()==1 || 1 + queu.size() + clusters_accepted.size()  >= maxnumclusters)
        {
            clusters_accepted.push_back(current_idx);
            continue;
        }

        //create the current data input
        std::vector<float> x_current, xtimes;
        for(auto & idx : current_idx)
        {
            for(int j=0; j < indim; j++)  x_current.push_back(xin[indim*mapx[idx] + j]);     
            xtimes.push_back(xin[indim*mapx[idx]]);
        }

        cv::Mat dys, xembed;
        compute_affinity(snet, x_current, dys, xembed, max_data_length, metric_learning_method, 
                         dysmax, first_loop, return_xembed);                 

        if(first_loop)
        {
            dys0 = dys;
            xembed0 = xembed;
        }
        //std::cout << "dysmax=" << dysmax << std::endl;


        //std::cout << "embeds=" << points << std::endl;
        //std::cout << "dist=" << dys << std::endl;
        //std::cout << "clustering\n";

        std::vector<int> i2c_map;
        int kk = hier_clustering ? 2 : (m < maxnumclusters ? m: maxnumclusters);

        if(clustering_algo == "kmean")
        {
            double tol = 0.0001;
            int nitmax = 1000;
            cv::Mat cnters;
            kmeansclst(xembed, i2c_map, kk, cnters, rmax, tol, nitmax);
        }
        else
        {
            if(clustering_algo == "stoer_wagner")
            {
                stoer_wagner(dys, i2c_map, kk, rmax, allow_timeconflict ? -1 : dysmax);
            }
            else if(clustering_algo == "fiedler")
            {
                fiedler_cut(dys, i2c_map, kk, rmax,-1,1, allow_timeconflict ? -1 : dysmax);
            }
            else if(clustering_algo == "threshold")
            {
                thresholded_clusters(dys, xtimes, i2c_map, kk,  rmax);
            }
            else if(clustering_algo == "kmedoid")
            {
                double _rmax = rmax;
                std::vector<int> m2o;
                kmedoid(dys, i2c_map, kk, m2o, _rmax);
            }
            else
            {
                std::cout << "unknown clustering method:" << clustering_algo << std::endl;
                exit(0);
            }
        }

        //std::cout << "kk=" << kk << std::endl;

        if(kk == 1)
        {                
            //no change
            clusters_accepted.push_back(current_idx);
        }
        else
        {                
            std::vector<std::vector<size_t>> c_idxs(kk);
            for(int i=0; i<m; i++)
            {
                c_idxs[i2c_map[i]].push_back(current_idx[i]);
            }

            if(hier_clustering)
            {      
                //std::cout << queu.size() << " " << clusters_accepted.size() << " " << c_idxs.size() << std::endl;
                if(queu.size() + clusters_accepted.size() + c_idxs.size() <= maxnumclusters)
                {                        
                    for(auto & cidx : c_idxs)
                    {
                        queu.push_back(cidx);
                    }
                }
                else
                {                        
                    clusters_accepted.push_back(current_idx);
                }
            }
            else
            {                         
                for(auto & cidx : c_idxs)
                {
                    clusters_accepted.push_back(cidx);
                }                
            }
        }  
    }
    
    int n_clusters = clusters_accepted.size(); 
    i2c_map_final.resize(nx);
        
    for(int c=0; c< n_clusters; c++)
    {
        for(auto & idx: clusters_accepted[c])
        {
            i2c_map_final[idx] = c;
        }
    }
}

void cluster_embedings_enssemble(std::vector<std::shared_ptr<TSetNet>> snets, std::vector<float>& xin, std::vector<int>& mapx, 
                       std::vector<std::vector<size_t>>& clusters_accepted, std::vector<int>& i2c_map_final, bool hier_clustering, 
                       std::vector<double> rmaxs, bool allow_timeconflict,
                      std::string clustering_algo, int maxnumclusters, int max_data_length, 
                       std::string metric_learning_method, float dysmax_e, bool return_xembed, cv::Mat& dys0, cv::Mat& xembed0)
{
    clusters_accepted.clear();
    const int indim = snets[0]->input_dim();
    if(mapx.empty())
    {
        for(int i=0; i< xin.size()/indim; i++) mapx.push_back(i);
    }
    
    const int nx = mapx.size();
    
    if(clustering_algo == "threshold")
    {
        hier_clustering = false;
    }
    
    //hierarchical clustering
    std::list<std::vector<size_t>> queu;

    std::vector<size_t> start_idx;
    for(int i=0; i< nx; i++) start_idx.push_back(i);

    queu.push_back(start_idx);        

    while(!queu.empty())
    {
        std::vector<size_t> current_idx = queu.front();
        queu.pop_front();

        const int m = current_idx.size();
        bool first_loop = m == nx;

        if(current_idx.size()==1 || 1 + queu.size() + clusters_accepted.size()  >= maxnumclusters)
        {
            clusters_accepted.push_back(current_idx);
            continue;
        }

        //create the current data input
        std::vector<float> x_current, xtimes;
        for(auto & idx : current_idx)
        {
            for(int j=0; j < indim; j++)  x_current.push_back(xin[indim*mapx[idx] + j]);     
            xtimes.push_back(xin[indim*mapx[idx]]);
        }

        std::vector<std::vector<double>> dysvec (m*m);
        float dysmax = dysmax_e;
        for (int i=0; i<snets.size(); i++)
        {
            cv::Mat dis, xembed;
            float dismax = dysmax_e;
            compute_affinity(snets[i], x_current, dis, xembed, max_data_length, metric_learning_method, 
                             dismax, first_loop, return_xembed);                 

            if(i==0 && first_loop)
            {
                dys0 = dis;
                xembed0 = xembed;
                
                if (dismax>0 && dysmax < dismax /rmaxs[i])
                {
                    dysmax = dismax /rmaxs[i];
                }
            }
            
            //scaling 
            for (int u=0; u < dis.rows; u++)
            {
                for (int v=u+1; v < dis.cols; v++)
                {
                    int npix = u*dis.cols + v;
                    dysvec[npix].push_back(dis.at<double>(u,v) / rmaxs[i]);
                }
            }
        }
        
        cv::Mat dys(m, m, CV_64F);
        for (int u=0; u < m; u++)
        {
            dys.at<double>(u,u) = 0;
            for (int v=u+1; v < m; v++)
            {
                int npix = u*dys.cols + v;
                //find the median
                int j = dysvec[npix].size() / 2;
                std::nth_element(dysvec[npix].begin(), dysvec[npix].begin() + j, dysvec[npix].end()); 
                dys.at<double>(u,v) = dysvec[npix][j];
                dys.at<double>(v,u) = dys.at<double>(u,v);
            }
        }
        double rmax = 1;
        
        //std::cout << "dysmax=" << dysmax << std::endl;


        //std::cout << "embeds=" << points << std::endl;
        //std::cout << "dist=" << dys << std::endl;
        //std::cout << "clustering\n";

        std::vector<int> i2c_map;
        int kk = hier_clustering ? 2 : (m < maxnumclusters ? m: maxnumclusters);

        if(clustering_algo == "kmean")
        {
            std::cout << "kmean not implemented for enssemble." << std::endl;
            exit(0);
        }
        else
        {
            if(clustering_algo == "stoer_wagner")
            {
                stoer_wagner(dys, i2c_map, kk, rmax, allow_timeconflict ? -1 : dysmax);
            }
            else if(clustering_algo == "fiedler")
            {
                fiedler_cut(dys, i2c_map, kk, rmax,-1,1, allow_timeconflict ? -1 : dysmax);
            }
            else if(clustering_algo == "threshold")
            {
                thresholded_clusters(dys, xtimes, i2c_map, kk,  rmax);
            }
            else if(clustering_algo == "kmedoid")
            {
                double _rmax = rmax;
                std::vector<int> m2o;
                kmedoid(dys, i2c_map, kk, m2o, _rmax);
            }
            else
            {
                std::cout << "unknown clustering method:" << clustering_algo << std::endl;
                exit(0);
            }
        }

        //std::cout << "kk=" << kk << std::endl;

        if(kk == 1)
        {                
            //no change
            clusters_accepted.push_back(current_idx);
        }
        else
        {                
            std::vector<std::vector<size_t>> c_idxs(kk);
            for(int i=0; i<m; i++)
            {
                c_idxs[i2c_map[i]].push_back(current_idx[i]);
            }

            if(hier_clustering)
            {      
                //std::cout << queu.size() << " " << clusters_accepted.size() << " " << c_idxs.size() << std::endl;
                if(queu.size() + clusters_accepted.size() + c_idxs.size() <= maxnumclusters)
                {                        
                    for(auto & cidx : c_idxs)
                    {
                        queu.push_back(cidx);
                    }
                }
                else
                {                        
                    clusters_accepted.push_back(current_idx);
                }
            }
            else
            {                         
                for(auto & cidx : c_idxs)
                {
                    clusters_accepted.push_back(cidx);
                }                
            }
        }  
    }
    
    int n_clusters = clusters_accepted.size(); 
    i2c_map_final.resize(nx);
        
    for(int c=0; c< n_clusters; c++)
    {
        for(auto & idx: clusters_accepted[c])
        {
            i2c_map_final[idx] = c;
        }
    }
}

void validatetracksetnet(QJsonObject root, int seed)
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

    double rmax = 1.;
    get_parameter_json(root, "rmax", rmax);
    double dmax = -1;
    get_parameter_json(root, "dmax", dmax);
    std::string clustering_algo = "stoer_wagner";
    get_parameter_json(root, "clustering_algo", clustering_algo);
    bool hier_clustering = false;
    get_parameter_json(root, "hier_clustering", hier_clustering);
    int maxnumclusters = 1000000;
    get_parameter_json(root, "maxnumclusters", maxnumclusters);
    bool allow_timeconflict = false;
    get_parameter_json(root, "allow_timeconflict", allow_timeconflict);       
    
    //load the model file
    std::shared_ptr<TSetNet> snet;
    QJsonObject parms;
    
    if(!root["jitscript"].isNull())
    {                        
        QJsonObject jitscriptObj = root["jitscript"].toObject();
        std::string modelfile = jitscriptObj["modelfile"].toString().toStdString();
        QJsonArray inputsArray = jitscriptObj["prms"].toArray();
        int jitd_model = inputsArray[0].toInt();
        int jitindim = inputsArray[1].toInt();        
        double jitthr = inputsArray[2].toDouble();
        //std::cout << inputsArray[0].toInt() << std::endl;        

        snet = std::shared_ptr<TSetNet>(new tsJitScript(modelfile, jitd_model, jitindim, jitthr));  
        parms["use_motion"] = 1;
        get_parameter_json(jitscriptObj, "timescale", timestep);
        get_parameter_json(jitscriptObj, "xyscale", normimsize);
        //batchsize = 1;
    }
    else
    {
        //torch::load(snet, modelfilename);    
        loadTSetNet(modelfilename, snet, parms);      

    }
    std::cout << "model loaded from " << modelfilename << std::endl;
    snet->eval();
    std::cout << "thr=" << snet->thr().item<float>() << std::endl;
    
    //QJsonDocument doc(parms);
    //QString strJson(doc.toJson(QJsonDocument::Compact));
    //std::cout << strJson.toStdString() << std::endl;
    
    //snet->_marg = snet->register_parameter("_marg",torch::ones(1));
    //saveTSetNet("tmpnet.pt", snet, parms);        
    //exit(0);

    set_appfeature(parms);
    int use_appearance = 0;
    get_parameter_json(parms, "use_appearance", use_appearance);
    int use_motion = 0;
    get_parameter_json(parms, "use_motion", use_motion);
    bool use_size = false;
    get_parameter_json(parms, "use_size", use_size);
    
    //read the test sequences
    std::vector<SequenceInfo> testsequences;
    read_sequences_from_json(root, "testsequences", testsequences);  
    
    std::string netmodel = parms["netmodel"].toString().toStdString();
    std::string metric_learning_method = parms["metric_learning_method"].toString().toStdString();
    if(parms.contains("timestep"))
    {
        timestep = parms["timestep"].toDouble();
    }
    if(parms.contains("normimsize"))
    {
        normimsize = parms["normimsize"].toDouble();
    }
    
    std::cout << "netmodel:" << netmodel << std::endl;
    std::cout << "metric_learning_method:" << metric_learning_method << std::endl;    
    std::cout << "timestep=" << timestep <<std::endl;
    std::cout << "normimsize=" << normimsize <<std::endl;
    std::cout << "clustering_algo:" << clustering_algo << std::endl;
    const int indim = snet->input_dim();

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
    
    //set the cluster radius
    rmax *= snet->thr().item<float>();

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
        
        //std::string fname = "xreverse.txt";
        //std::ofstream fx(fname, std::ofstream::out);
        //int x = 285, y = 284;
        //int tme = 0;
        //    for(; x< 400; x+=3)
        //    {
        //        fx << std::setw(15) << tme << " "
        //            << std::setw(15) << x << " "
        //            << std::setw(15) << y << " "
        //            << std::endl;
        //        tme += 10;
        //    }
        
        //for(; x > 350; x -=3)
        //{
        //    fx << std::setw(15) << tme << " "
        //            << std::setw(15) << x << " "
        //            << std::setw(15) << y << " "
        //            << std::endl;
        //        tme += 10;
        //}
        //    fx.close();
        
        
        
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
            labins.push_back(std::vector<int>());
            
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
        
        std::cout << "testing:\n";
        std::vector<std::vector<float>> xtest;
        std::vector<std::vector<float>> ytest_full;
        std::vector<std::string> scenenotes;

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
            sample_trackset_from_vids(ntest, testsequences, xtest, ytest_full, scenenotes, opt);
        }
        
        TrackingPerformanceStats trPSt;
        std::vector<std::string> testbinfiles;
        float ap, perfct, successrate;
        std::vector<int> worst_idx;
        //test_tsetnet_km(snet, batchsize, xtest, ytest_full, test_err, fp, fn, ap, perfct, successrate, worst_idx, 
        //                metric_learning_method, clustering_algo, rmax);           
        test_tsetnet(snet, 0, batchsize, xtest, ytest_full, testbinfiles, trPSt, ap, perfct, successrate, 
                     worst_idx, metric_learning_method, true);
                
        float test_err = 100*trPSt.pair_assigment_error();
        float pair_recall = 100*trPSt.pair_recall();
        float pair_prec = 100*trPSt.pair_precision();
        float qclasserr = 100*trPSt.lastframe_querry_error();
        
        std::cout << "pair error (1 - randIndx)= " << test_err << " rec=" << pair_recall << " prec=" << pair_prec 
            << " mAP=" << ap << " lastfr qerr=" << qclasserr << " successrate=" << successrate << std::endl;
        //exit(0);

        //select a few examples
        std::vector<int> sidset = {15, 25, 32, worst_idx[0], worst_idx[1], worst_idx[2]};
        for(int s=0; s <sidset.size(); s++)
        {
            int sidx = sidset[s];
            //std::cout << "        y= " << ytest[sidx] << std::endl;
            std::vector<int> labin;
            int nx = ytest_full[sidx].size()/YLABDIM;
            for(int i=0; i< nx; i++)
            {
                int y = ytest_full[sidx][YLABDIM*i];
                labin.push_back(y);
            }
            xins.push_back(xtest[sidx]);
            labins.push_back(labin);
            outputnames.push_back(std::to_string(s));
            
            if(!opt.simul)
            {
                std::cout << scenenotes[sidx] << std::endl;
            }
            
            //save to a text file
            std::string fname = outdir + "/clst_" + std::to_string(s) + ".txt";
            std::ofstream fx(fname, std::ofstream::out);
            
            //std::string gtfname = outdir + "/gt_" + std::to_string(s) + ".txt";
            //std::ofstream gtfx(gtfname, std::ofstream::out);
            for(int i=0; i< nx; i++)
            {
                if(xtest[sidx][indim*i]>=0)
                {
                    for(int j=0; j< indim; j++)
                    {
                        fx << std::setw(15) << xtest[sidx][indim*i + j] << " ";
                    }
                    fx  << std::endl;
                    
                    //for(int j=0; j< YLABDIM; j++)
                    //{
                    //    gtfx << std::setw(15) << ytest_full[sidx][YLABDIM*i + j] << " ";
                    //}
                    //gtfx  << std::endl;
                }                                   
            }
            fx.close();
            //gtfx.close();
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

    for(int q=0; q < xins.size(); q++)
    {        
        std::string clusterimfile, gtimfile, p3dfile="track3d.txt", distfile="dist.txt", embedfile="embeds.txt";
        if(datafile.length()>0)
        {
            clusterimfile = "clusters.png";
        }        
        else
        {
            clusterimfile = outdir + "/clusters_" + outputnames[q] + ".png";
            gtimfile = outdir + "/groundtruth_" + outputnames[q] + ".png";
            p3dfile = outdir + "/p3d_" + outputnames[q] + ".txt";
            distfile = outdir + "/mds_" + outputnames[q] + ".txt";
            embedfile = outdir + "/emb_" + outputnames[q] + ".txt";
        }        
        
        std::vector<int> mapx;        
        for (int i=0; i<xins[q].size()/indim; i++)
        {
            //collect the valid entries where the time stamp >=0            
            if(xins[q][indim*i] >=0 ) mapx.push_back(i);
        }
                
        std::cout << outputnames[q] << ": seq len=" << mapx.size() << std::endl;
        float dysmax = dmax;
        bool return_xembed = true;
        cv::Mat dys0, xembed0;
        
        //clustering embeddings
        std::vector<std::vector<size_t>> clusters_accepted;  
        std::vector<int> i2c_map_final;
        cluster_embedings(snet, xins[q], mapx, 
                       clusters_accepted, i2c_map_final, hier_clustering, rmax, allow_timeconflict,
                       clustering_algo, maxnumclusters, opt.max_data_length, 
                       metric_learning_method, dysmax, return_xembed, dys0, xembed0);
                
        int n_clusters = clusters_accepted.size();        
        
        //compute errors
        if(labins[q].size()>0)
        {
            TrackingPerformanceStats trPSt;
            trPSt.count_error_objs = true;
            trackset_perfeval(xins[q], indim, mapx, i2c_map_final, labins[q], timestep, trPSt);
            std::cout
                << "       obj err"
                << "    occ failed"
                << "    g-impurity"
                << "    r-impurity"
                << "     track err"
                << "      pair err" 
                << "   pair recall"
                << "     pair prec"
                << "     ID change"
                << "     ID switch"
                << "   lastfr qerr"
                << std::endl;   
            std::cout
                << std::setw(14) << 100*trPSt.error_objs()
                << std::setw(14) << 100*trPSt.occlusion_fail()
                << std::setw(14) << trPSt.g_impurity()
                << std::setw(14) << trPSt.r_impurity()
                << std::setw(14) << 100*trPSt.error_tracks()
                << std::setw(14) << 100*trPSt.pair_assigment_error() 
                << std::setw(14) << 100*trPSt.pair_recall()
                << std::setw(14) << 100*trPSt.pair_precision()
                << std::setw(14) << 100*trPSt.ID_change()
                << std::setw(14) << 100*trPSt.ID_switch()
                << std::setw(14) << 100*trPSt.lastframe_querry_error()
                << std::endl;                                
        }

        visualize_track_clusters(xins[q], indim, mapx, i2c_map_final, n_clusters, dys0,  labins[q], selected_objects, timestep, normimsize,
                                 clusterimfile, gtimfile, p3dfile, distfile);
        if(!xembed0.empty()) visualize_embeds(xembed0, i2c_map_final, embedfile);
        
        if(!root["snapshots"].isNull() && trackres_dirs[q].size()>0)
        {            
            visualize_track_clusters_on_im(xins[q], indim, xbox[q], mapx, i2c_map_final, 
                                    imgins[q], timestep, normimsize, outdir + "/" + trackres_dirs[q]);
        }
    }
}


//EM clustering
void multiline_fit(const std::vector<float>& xin, std::vector<int>& i2c_map, int kk)
{
    int n = xin.size() /3;

    std::vector<std::vector<double>> prms(kk);
    std::vector<double> stt(kk), st(kk), sx(kk), sxt(kk), sy(kk), syt(kk), sn(kk), xc(kk), yc(kk);

    //E
    for(int c=0; c< kk; c++)
    {
        sn[c] = stt[c] = st[c] =0;
        sx[c] = sxt[c] = sy[c] = syt[c] = 0;
    }

    for(int i=0; i< n; i++)
    {
        int c = i2c_map[i];

        float kdt = xin[i*3];
        float kdx = xin[i*3 +1];
        float kdy = xin[i*3 +2];

        stt[c] += kdt*kdt;
        st[c] += kdt;
        sx[c] += kdx;
        sxt[c] += kdx * kdt;
        sy[c] += kdy;
        syt[c] += kdy*kdt;

        xc[c] = kdx;
        yc[c] = kdy;
        sn[c]++;
    }

    for(int c=0; c< kk; c++)
    {
        double det = st[c]*st[c] - stt[c]*sn[c];
        double detx = sxt[c]*st[c] - sx[c]*stt[c];
        double detvx = sx[c]*st[c] - sxt[c]*sn[c];
        double dety = syt[c]*st[c] - sy[c]*stt[c];
        double detvy = sy[c]*st[c] - syt[c]*sn[c];

        double x0, y0, vx, vy;

        if(det==0)
        {
            x0 = xc[c];
            y0 = yc[c];
            vx = 0;
            vy = 0;
        }
        else
        {
            x0 = detx/det;
            vx = detvx/det;
            y0 = dety/det;
            vy = detvy/det;
        }

        prms[c].resize(4);
        prms[c][0] = x0;
        prms[c][1] = y0;
        prms[c][2] = vx;
        prms[c][3] = vy;
    }

    //M

    for(int i=0; i< n; i++)
    {
        float kdt = xin[i*3];
        float kdx = xin[i*3 + 1];
        float kdy = xin[i*3 + 2];

        int cmin;
        double rmin;

        for(int c = 0; c<kk; c++)
        {
            double x0 = prms[c][0];
            double y0 = prms[c][1];
            double vx = prms[c][2];
            double vy = prms[c][3];

            double rx = kdx - x0 - vx*kdt;
            double ry = kdy - y0 - vy*kdt;

            double r = sqrt(rx*rx + ry*ry);

            if(c==0 || r < rmin)
            {
                rmin = r;
                cmin = c;
            }
        }

        i2c_map[i] = cmin;
    }
}
