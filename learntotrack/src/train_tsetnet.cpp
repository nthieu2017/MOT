#include "validate_tsetnet.h"
#include "json_utils.h"
#include <random>
#include <QDir>
#include <QJsonArray>
#include <QJsonDocument>
#include "tracksetsim.h"
#include <torch/nn/parallel/data_parallel.h>

extern std::default_random_engine generator;

extern void set_seed(int m);

at::Tensor pdist1(at::Tensor A, double eps= 1.e-14)
{
    auto prod = torch::mm(A, A.t());
    auto norm = prod.diag().unsqueeze(1).expand_as(prod);
    auto res = (norm + norm.t() - 2 * prod).clamp(0);
    return res.clamp(eps).sqrt();
}

at::Tensor triplet_loss(at::Tensor embed_a, at::Tensor embed_p, at::Tensor embed_n, float margin=1)
{
    //NOTE: torch::triplet_margin_loss doesn't work :(
    auto loss =  torch::relu((embed_a - embed_p).pow(2).sum({1}) - (embed_a - embed_n).pow(2).sum({1}) + margin);
    loss = torch::mean(loss);

    return loss;
}

at::Tensor triplet_loss2(at::Tensor embed_a, at::Tensor embed_p, at::Tensor embed_n, float fp_weight=1, float margin=1, int normdis=2)
{
    //NOTE: torch::triplet_margin_loss doesn't work :(
    auto loss =  normdis == 1 ? (embed_a - embed_p).pow(2).sum({1}).sqrt() + fp_weight*torch::relu(margin - (embed_a - embed_n).pow(2).sum({1}).sqrt())
                              : (embed_a - embed_p).pow(2).sum({1}) + fp_weight*torch::relu(margin - (embed_a - embed_n).pow(2).sum({1}));
    loss = torch::mean(loss);

    return loss;
}

at::Tensor triplet_loss3(at::Tensor ap_dist, at::Tensor an_dist, at::Tensor thr, float fp_weight=1, float margin=1)
{
    //NOTE: torch::triplet_margin_loss doesn't work :(
    auto loss =  torch::relu(ap_dist - thr + 0.5*margin)
        + fp_weight*torch::relu(0.5*margin + thr - an_dist) + torch::relu(ap_dist - an_dist + margin);
    loss = torch::mean(loss);

    return loss;
}


//This methods finds all available triplets in a batch given by the classes provided in labels, and select
//triplets based on semihard sampling introduced in 'Deep Metric Learning via Lifted Structured Feature Embedding'.
//
//Args:
//    batch:  np.ndarray or torch.Tensor, batch-wise embedded training samples.
//    labels: np.ndarray or torch.Tensor, ground truth labels corresponding to batch.
//Returns:
//    list of sampled data tuples containing reference indices to the position IN THE BATCH.
at::Tensor semihard_triplet_loss(at::Tensor embeds, at::Tensor clabels, at::Tensor thr, float margin=1, float fp_weight=1, int normdis = 2)
{
    int nbatch = clabels.size(0);
    //std::cout << embeds.sizes() << std::endl;
    //auto dist = pdist1(embeds);
    auto dist = torch::cdist(embeds, embeds).clamp(0);
    //std::cout << dist << std::endl;

    bool homobatch = false;                     //true if the batch contains samples from onle class only

    std::vector<float> pidx, nidx;              //indexes of selected positive and negative samples per row
    //std::vector<at::Tensor> pos_t, anch_t, neg_t;
    for(int i=0; i<nbatch; i++)
    {
        float c = clabels[i].item<float>();
        auto pos = clabels == c;
        pos[i] = 0;
        auto neg = clabels != c;

        pos = pos.to(torch::kCUDA);
        neg = neg.to(torch::kCUDA);

        //max distance to samples of the same class
        auto pos_idx = torch::nonzero_numpy(pos)[0];            //indexes of positives

        if(pos_idx.numel()==0) continue;

        auto max_pos_dist = dist[i].index(pos_idx).max();

        //negatives that closer than the farthest positive
        auto close_neg =  torch::mul(neg, (dist[i] < max_pos_dist).view({nbatch,-1}));
        auto close_neg_idx = torch::nonzero_numpy(close_neg)[0];

        //min distance to the samples of a different class
        auto neg_idx = torch::nonzero_numpy(neg)[0];

        //std::cout << "neg_idx #:" << neg_idx.numel() << std::endl;

        if(neg_idx.numel()==0)
        {
            //std::cout << "homogeneous batch\n";
            homobatch = true;
        }

        if(homobatch)
        {
            int p = pos_idx[std::uniform_int_distribution<int>(0, pos_idx.size(0)-1)(generator)].item<float>();
            //pos_t.push_back(embeds[p].view({1,-1}));
            //anch_t.push_back(embeds[i].view({1,-1}));
            pidx.push_back(p);
        }
        else
        {
            auto min_neg_dist = dist[i].index(neg_idx).min();

            //positives that are further than the closest negative
            auto far_pos = torch::mul(pos, (dist[i] > min_neg_dist).view({nbatch,-1}));
            auto far_pos_idx = torch::nonzero_numpy(far_pos)[0];

            //std::cout << far_pos_idx.size(0) << std::endl;

            int p;
            if(far_pos_idx.size(0)>0)
            {
                p = far_pos_idx[std::uniform_int_distribution<int>(0, far_pos_idx.size(0)-1)(generator)].item<float>();
                //std::cout << "sh pos selected:" << p << std::endl;
            }
            else
            {
                p = pos_idx[std::uniform_int_distribution<int>(0, pos_idx.size(0)-1)(generator)].item<float>();
                //std::cout << "trivial pos selected:" << p << std::endl;
            }

            int n;
            if(close_neg_idx.size(0)>0)
            {
                n = close_neg_idx[std::uniform_int_distribution<int>(0, close_neg_idx.size(0)-1)(generator)].item<float>();
                //std::cout << "sh neg selected:" << n << std::endl;
            }
            else
            {
                n = neg_idx[std::uniform_int_distribution<int>(0, neg_idx.size(0)-1)(generator)].item<float>();
                //std::cout << "trivial neg selected:" << n << std::endl;
            }

            //std::cout << i << " " << p << " " << n << std::endl;

            pidx.push_back(p);
            nidx.push_back(n);

            //pos_t.push_back(embeds[p].view({1,-1}));
            //anch_t.push_back(embeds[i].view({1,-1}));
            //neg_t.push_back(embeds[n].view({1,-1}));

            //        std::cout << "max_pos_dist=" << max_pos_dist.item<float>() << "\n"
            //                  << "min_neg_dist=" << min_neg_dist.item<float>() << std::endl;

            //        std::cout <<  far_pos_idx.view({1,-1}) << std::endl;

            //        std::cout <<  close_neg_idx.view({1,-1}) << std::endl;
        }

    }

    at::Tensor posidxs = torch::from_blob(pidx.data(),{pidx.size(),1}, torch::kFloat).clone().to(torch::kLong).cuda();
    at::Tensor negidxs = torch::from_blob(nidx.data(),{nidx.size(),1}, torch::kFloat).clone().to(torch::kLong).cuda();

    at::Tensor ap_dist = dist.gather(1, posidxs);
    at::Tensor an_dist = dist.gather(1, negidxs);

    if(pidx.size()==0)
    {
        return torch::ones({1}).cuda();
    }
    else
    {
        if(homobatch)
        {
            auto loss =  torch::relu(ap_dist - thr + 0.5*margin);

            loss = torch::mean(loss) + torch::relu(0.5*margin - thr);
            return loss;
        }
        else
        {
            return triplet_loss3(ap_dist, an_dist, thr, fp_weight, margin) + torch::relu(0.5*margin - thr);
        }
    }
}

int compute_medoid(at::Tensor dist, at::Tensor clabels, std::map<int,int>& c2i, at::Tensor& pos_cc, at::Tensor& medoid_idxs)
{
    int n = clabels.size(0);

    //mask for pair of samples of same class
    auto cc = clabels.t().repeat({n, 1});
    //std::cout << cc << std::endl;
    //std::cout << clabels.t() << std::endl;

    pos_cc = cc==(cc.t()).to(torch::kFloat);                 //class similarity matrix, returns 1 for pairs of samples that belong to the same class
    //std::cout << "pos_cc=" << pos_cc << std::endl;
    auto pos_dist_sum = (pos_cc*dist).sum({0});              //sum of distances to the samples of the same class

    //find the proxies (as medoids)
    //std::cout << "pos_dist_sum=" << pos_dist_sum.view({1,-1}) << std::endl;
    c2i.clear();
    std::map<int,float> min_d;
    for(int i=0; i<n; i++)
    {
        float c = clabels[i].item<float>();
        float d_sum = pos_dist_sum[i].item<float>();        //sum of distances from the ith sample to the samples of the same class
        if(min_d.find(c) == min_d.end())
        {
            min_d[c] = d_sum;                               //computes the minimum sum of distances within class c
            c2i[c] = i;                                     //determine the index of the medoid of class c
        }
        else if(d_sum < min_d[c])
        {
            min_d[c] = d_sum;
            c2i[c] = i;
        }
    }

    std::vector<float> cidx;
    for(auto &p : c2i)
    {
        //std::cout << "c=" << p.first << " i=" << p.second << " dsum=" << min_d[p.first] << std::endl;
        cidx.push_back(p.second);
    }
    //    for(int i=0; i<n; i++)
    //    {
    //        float c = clabels[i].item<float>();
    //        std::cout << "i=" << i << " c=" << c << std::endl;
    //    }
    //proxies' indexes

    medoid_idxs = torch::from_blob(cidx.data(),{cidx.size()}, torch::kFloat).clone().to(torch::kLong).cuda();
    //std::cout << "medoid_idxs=" << medoid_idxs.view({1,-1}) << std::endl;

    return cidx.size();
}

at::Tensor proxy_nca_loss(at::Tensor embeds, at::Tensor clabels, at::Tensor thr, float margin=1, float fp_weight=1)
{
    int n = clabels.size(0);
    //std::cout << "embed size=" << embeds.sizes() << std::endl;
    //auto dist = pdist1(embeds);
    auto dist = torch::cdist(embeds, embeds).clamp(0);

    //determine the medoids
    at::Tensor pos_cc;                                      //class similarity matrix
    std::map<int,int> c2i;                                  //mapping each class to the index of its medoid
    at::Tensor proxy_ids;                                   //indexes of medoids
    const int nproxies = compute_medoid(dist, clabels, c2i, pos_cc, proxy_ids);

    //positive proxies indexes
    std::vector<float> pos_cidx(n);
    for(int i=0; i<n; i++)
    {
        float c = clabels[i].item<float>();
        pos_cidx[i] = c2i[c];
    }

    at::Tensor pos_proxy_ids = torch::from_blob(pos_cidx.data(),{n}, torch::kFloat).clone().to(torch::kLong).cuda();
    //std::cout << "pos_proxy_ids=" << pos_proxy_ids << std::endl;

    //auto embed_p = embeds.index_select(0, pos_proxy_ids);
    //std::cout << "embed_p size=" << embed_p.sizes() << std::endl;
    at::Tensor ap_dist = dist.gather(1, pos_proxy_ids.view({-1,1}));

    //computes nca loss
    auto dist_proxy = dist.index_select(1,proxy_ids);
    //std::cout << "dist_proxy=\n" << dist_proxy << std::endl;

    auto pos_proxy = pos_cc.index_select(1,proxy_ids).to(torch::kFloat);
    //std::cout << "pos_proxy=\n" << pos_proxy << std::endl;

    if(nproxies == 1)
    {
        //just one class
        //auto loss =  (embeds - embed_p).pow(2).sum({1});
        auto loss =  torch::relu(ap_dist - thr + 0.5*margin);
        loss = torch::mean(loss) + torch::relu(0.5*margin - thr);
        return loss;
    }
    else
    {
        //distances to negative proxies
        at::Tensor min_neg_dist, loc;
        std::tie(min_neg_dist, loc)  = dist_proxy.masked_fill(pos_proxy.to(torch::kBool), 1e10).min(1);     //compute distance to nearest negative proxies
        //std::cout << "loc=" << loc << std::endl;
        //std::cout << "min_neg_dist\n" << min_neg_dist << std::endl;
        std::vector<float> neg_cidx(n);
        for(int i=0; i<n; i++)
        {
            float c = loc[i].item<float>();
            neg_cidx[i] = c2i[c];
        }
        at::Tensor neg_proxy_ids = torch::from_blob(neg_cidx.data(),{n}, torch::kFloat).clone().to(torch::kLong).cuda();
        //std::cout << "neg_proxy_ids=" << neg_proxy_ids << std::endl;

        //auto embed_n = embeds.index_select(0, neg_proxy_ids);
        at::Tensor an_dist = dist.gather(1, neg_proxy_ids.view({-1,1}));

        //auto loss = triplet_loss2(embeds, embed_p, embed_n, fp_weight);
        auto loss =  triplet_loss3(ap_dist, an_dist, thr, fp_weight, margin) + torch::relu(0.5*margin - thr);
        //std::cout << "nca_loss=" << loss << std::endl;

        return loss;
    }
}

at::Tensor kmedoid_loss(at::Tensor embeds, at::Tensor clabels, at::Tensor thr, float margin=1, float fp_weight=1)
{
    int n = clabels.size(0);
    //std::cout << "embed size=" << embeds.sizes() << std::endl;
    //auto dist = pdist1(embeds);
    auto dist = torch::cdist(embeds, embeds).clamp(0);

    at::Tensor pos_cc;                                      //class similarity matrix
    std::map<int,int> c2i;                                  //mapping each class to the index of its medoid
    at::Tensor medoid_idxs;
    const int nmedoids = compute_medoid(dist, clabels, c2i, pos_cc, medoid_idxs);

    //distance to medoids
    auto dist_to_medoids = dist.index_select(1, medoid_idxs);
    //std::cout << "dist_to_medoids size=" << dist_to_medoids.sizes() << std::endl;

    //sample-to-medoid similarity by label
    auto sample_to_medoids_sim = pos_cc.index_select(1, medoid_idxs);
    //std::cout << "sample_to_medoids_sim size=" << sample_to_medoids_sim.sizes() << std::endl;

    auto err = torch::where(sample_to_medoids_sim, torch::relu(dist_to_medoids - thr + 0.5*margin),
                            fp_weight*torch::relu(thr + 0.5*margin - dist_to_medoids) );

    return  err.mean() + torch::relu(0.5*margin - thr);
}

at::Tensor kmean_loss(at::Tensor embeds, at::Tensor clabels, at::Tensor thr, float margin=1, float fp_weight=1)
{
    int n = clabels.size(0);
    //std::cout << "n=" << n << std::endl;

    //list of indexes per class
    std::map<int,std::vector<float>> c2i;

    for(int i=0; i<n; i++)
    {
        float c = clabels[i].item<float>();

        if(c2i.find(c) == c2i.end())
        {
            c2i[c] = std::vector<float>();
        }

        c2i[c].push_back(i);
    }

    int ncenters = c2i.size();
    std::vector<at::Tensor> c_mean_vec;
    std::vector<float> c_lab_vec;
    for(auto &p : c2i)
    {
        c_lab_vec.push_back(p.first);

        //index to the samples
        const int nc = p.second.size();
        at::Tensor c_ids = torch::from_blob(p.second.data(),{nc}, torch::kFloat).clone().to(torch::kLong).cuda();

        //std::cout << "c_ids:" << c_ids.view({1,-1}) << std::endl;

        //samples that belong to this cluster
        auto embed_c = embeds.index_select(0, c_ids);
        //std::cout << "embed_c: " << embed_c.sizes() << std::endl;

        auto c_mean = embed_c.mean({0});
        //std::cout << "c_mean size: " << c_mean.sizes() << std::endl;

        c_mean_vec.push_back(c_mean.view({1,-1}));
    }

    auto c_means = torch::cat(c_mean_vec);
    //std::cout << "c_means size: " << c_means.sizes() << std::endl;

    //std::cout << "clabels=" << clabels.view({1,-1}) << std::endl;
    auto c_lab = torch::from_blob(c_lab_vec.data(),{c_lab_vec.size()}, torch::kFloat).clone().cuda();
    //std::cout << "c_lab=" << c_lab.view({1,-1}) << std::endl;

    auto dist_to_centers = torch::cdist(embeds, c_means).clamp(0);
    //std::cout << "dist size: " << dist_to_centers.sizes() << std::endl;

    auto cc1 = clabels.view({-1,1}).repeat({1, ncenters});
    auto cc2 = c_lab.view({1,-1}).repeat({n, 1});
    //std::cout << cc << std::endl;
    //std::cout << clabels.t() << std::endl;

    auto sim_cc = cc1==cc2;                 //class similarity matrix, returns 1 for pairs of samples that belong to the same class
    //std::cout << "sim_cc: " << sim_cc << std::endl;
    //std::cout << "sim_cc.size: " << sim_cc.sizes() << std::endl;

    auto err = torch::where(sim_cc, torch::relu(dist_to_centers - thr + 0.5*margin),
                            fp_weight*torch::relu(thr + 0.5*margin - dist_to_centers) );

    return  err.mean() + torch::relu(0.5*margin - thr);
}

//return the ratio of within-cluster to between-cluster variances
at::Tensor fisher_loss(at::Tensor embeds, at::Tensor clabels)
{
    int n = clabels.size(0);
    //std::cout << "n=" << n << std::endl;

    //list of indexes per class
    std::map<int,std::vector<float>> c2i;

    for(int i=0; i<n; i++)
    {
        float c = clabels[i].item<float>();

        if(c2i.find(c) == c2i.end())
        {
            c2i[c] = std::vector<float>();
        }

        c2i[c].push_back(i);
    }

    auto a_mean = embeds.mean({0});
    //at::Tensor all_var = (embeds - a_mean.view({1,-1}).repeat({n,1})).pow(2).sum();

    std::vector<at::Tensor> within_cluster_var_vec;
    std::vector<at::Tensor> between_cluster_var_vec;

    for(auto &p : c2i)
    {
        //index to the samples
        const int nc = p.second.size();
        at::Tensor c_ids = torch::from_blob(p.second.data(),{nc}, torch::kFloat).clone().to(torch::kLong).cuda();

        //std::cout << "c_ids:" << c_ids.view({1,-1}) << std::endl;

        //samples that belong to this cluster
        auto embed_c = embeds.index_select(0, c_ids);
        //std::cout << "embed_c: " << embed_c.sizes() << std::endl;

        auto c_mean = embed_c.mean({0});
        //std::cout << "c_mean: " << c_mean.sizes() << std::endl;

        //within-cluster variance
        auto c_var = (embed_c - c_mean).pow(2).sum();
        //std::cout << "c_var: " << c_var.item<float>() << std::endl;

        within_cluster_var_vec.push_back(c_var.view({1}));

        //between cluster variance
        auto m_var = nc*(c_mean - a_mean).pow(2).sum();
        between_cluster_var_vec.push_back(m_var.view({1}));
    }

    auto within_cluster_var = torch::cat(within_cluster_var_vec).sum();
    auto between_cluster_var = torch::cat(between_cluster_var_vec).sum();

    //std::cout << "all_var=" << all_var << std::endl;
    //std::cout << "within_cluster_var=" << within_cluster_var << "  " <<  "between_cluster_var=" << between_cluster_var << "  sum:" << within_cluster_var + between_cluster_var << std::endl;
    auto ratio_var = within_cluster_var/ (1 + between_cluster_var);

    //std::cout << " embed norm:" << embeds.pow(2).sum({1}) << std::endl;

    //exit(0);

    return ratio_var;
}

std::tuple<at::Tensor,at::Tensor> velocity_loss(at::Tensor inputs, at::Tensor embeds, at::Tensor gt_v,  at::Tensor clabels)
{
    int n = clabels.size(0);

    auto out_v = embeds.slice(1,0,2);

    //std::cout << "gt_v size=" << gt_v.sizes() << std::endl;
    //std::cout << "out_v size=" << out_v.sizes() << std::endl;
    //std::cout << "inputs size=" << inputs.sizes() << std::endl;
    //std::cout << "clabels=" << clabels.t() << std::endl;

    at::Tensor labset,t2,t3;
    std::tie<at::Tensor, at::Tensor, at::Tensor>(labset,t2,t3) = torch::unique_dim(clabels,0);
    //std::cout << "labset=" << labset << std::endl;
    int nlab = labset.size(0);

    auto mask_per_lab = clabels.t().repeat({nlab,1}) == labset.repeat({1, n});
    //std::cout << "mask_per_lab=" << mask_per_lab << std::endl;

    std::vector<at::Tensor> loss_resid_vec, loss_v_vec;
    for(int i=0; i<nlab; i++)
    {
        auto c_idx = torch::nonzero_numpy(mask_per_lab[i])[0];
        int nc = c_idx.numel();

        if(nc<=1) continue;

        auto data_s = inputs.index_select(0, c_idx).t();
        auto gt_v_s = gt_v.index_select(0, c_idx).t();
        auto v_s = out_v.index_select(0, c_idx).t();
        //std::cout << "c_idx=" << c_idx.view({1,-1}) << std::endl;
        //std::cout << "inputs=\n" << inputs.index_select(0, c_idx).t() << std::endl;
        //std::cout << "v_s=\n" << v_s  << std::endl;
        //std::cout << "gt_v=\n" << gt_v_s  << std::endl;

        //velocity errors
        auto v_loss_s = torch::mse_loss(v_s, gt_v_s);
        //std::cout << "v_loss_s=" << v_loss_s << std::endl;
        loss_v_vec.push_back(v_loss_s.view({1}));

        //residuals
        auto t_arr = data_s[0].repeat({nc,1});
        auto Dt = t_arr - t_arr.t();
        //std::cout << "Dt=\n" << Dt << std::endl;
        auto x_arr = data_s[1].repeat({nc,1});
        auto Dx = x_arr - x_arr.t();
        auto vx_arr = v_s[0].repeat({nc,1});
        auto ex = Dx - vx_arr*Dt;
        //std::cout << "ex=\n" << ex << std::endl;
        auto y_arr = data_s[2].repeat({nc,1});
        auto Dy = y_arr - y_arr.t();
        auto vy_arr = v_s[1].repeat({nc,1});
        auto ey = Dy - vy_arr*Dt;

        auto resid_s = torch::sqrt((ex.pow(2) + ey.pow(2)).sum().clamp(1.e-10)/(nc*(nc-1)));
        //std::cout << "resid_s=" << resid_s << std::endl;

        loss_resid_vec.push_back(resid_s.view({1}));
    }

    if(loss_v_vec.size()==0)
    {
        return std::tuple<at::Tensor,at::Tensor>(torch::ones({1}).cuda(),torch::ones({1}).cuda());
    }
    else
    {
        auto resid_loss = torch::cat(loss_resid_vec).mean();
        //std::cout << "resid_loss=" << resid_loss << std::endl;

        auto v_loss = torch::cat(loss_v_vec).mean();
        //std::cout << "v_loss=" << v_loss << std::endl;

        return std::tuple<at::Tensor,at::Tensor>(v_loss, resid_loss);
    }
}

//Function to utilise the distances of batch samples to compute their
//probability of occurence, and using the inverse to sample actual negatives to the resp. anchor.

//Args:
//    batch:        torch.Tensor(), batch for which the sampling probabilities w.r.t to the anchor are computed. Used only to extract the shape.
//    dist:         torch.Tensor(), computed distances between anchor to all batch samples.
//    labels:       np.ndarray, labels for each sample for which distances were computed in dist.
//    anchor_label: float, anchor label
//Returns:
//    distance_matrix, clamped to ensure no zero values are passed.
at::Tensor inverse_sphere_distances(at::Tensor dist, at::Tensor clabels, int dim, float anchor_label)
{
    int nbatch = clabels.size(0);

    //std::cout << dist << std::endl;
    //negated log-distribution of distances of unit sphere in dimension <dim>
    auto log_q_d_inv = ((2.0 - (float)dim) * torch::log(dist) - ((float)(dim-3) / 2) * torch::log(1.0 - 0.25 * (dist.pow(2)))).view({nbatch,-1});

    auto pos = (clabels == anchor_label).to(torch::kCUDA);
    auto zer = torch::zeros(pos.sizes()).to(torch::kCUDA);

    log_q_d_inv = torch::where(pos, zer, log_q_d_inv);
    auto max_loq_q = log_q_d_inv.max();

    auto q_d_inv = torch::where(pos, zer, torch::exp(log_q_d_inv - max_loq_q));
    //std::cout << q_d_inv << std::endl;

    return q_d_inv;
}

at::Tensor distweighted_triplet_loss(at::Tensor embeds, at::Tensor clabels)
{
    int nbatch = clabels.size(0);
    auto dist = pdist1(embeds);
    int dim = embeds.size(-1);

    bool homobatch = false;

    std::vector<at::Tensor> pos_t, anch_t, neg_t;
    for(int i=0; i<nbatch; i++)
    {
        float anchor_label = clabels[i].item<float>();
        auto pos = (clabels == anchor_label);
        pos[i] = 0;

        auto pos_idx = torch::nonzero_numpy(pos)[0];

        if(pos_idx.numel()==0) continue;

        int p = pos_idx[std::uniform_int_distribution<int>(0, pos_idx.size(0)-1)(generator)].item<float>();

        auto q_d_inv = inverse_sphere_distances(dist[i], clabels, dim, anchor_label).cpu();
        auto neg_idx = torch::nonzero_numpy(q_d_inv)[0];

        if(neg_idx.numel()==0)
        {
            //std::cout << "homogeneous batch\n";
            homobatch = true;
        }

        if(homobatch)
        {
            int p = pos_idx[std::uniform_int_distribution<int>(0, pos_idx.size(0)-1)(generator)].item<float>();
            pos_t.push_back(embeds[p].view({1,-1}));
            anch_t.push_back(embeds[i].view({1,-1}));
        }
        else
        {
            auto neg_prob = q_d_inv.index(neg_idx);
            //std::cout << neg_idx << std::endl;
            //std::cout << neg_prob << std::endl;
            std::vector<double> prob;
            for(int j=0; j< neg_prob.size(0); j++)
            {
                prob.push_back(neg_prob[j].item<float>());
            }
            int n = neg_idx[std::discrete_distribution<int>(prob.begin(), prob.end())(generator)].item<float>();
            //std::cout <<"i:" << i << " p:" << p << "  n:" << n << std::endl;

            pos_t.push_back(embeds[p].view({1,-1}));
            anch_t.push_back(embeds[i].view({1,-1}));
            neg_t.push_back(embeds[n].view({1,-1}));
        }
    }

    if(pos_t.size()==0)
    {
        return torch::ones({1}).cuda();
    }
    else
    {
        auto embed_p = torch::cat(pos_t);
        auto embed_a = torch::cat(anch_t);

        if(homobatch)
        {
            auto loss =  (embed_a - embed_p).pow(2).sum({1});
            loss = torch::mean(loss);
            return loss;
        }
        else
        {
            auto embed_n = torch::cat(neg_t);
            return triplet_loss2(embed_a, embed_p, embed_n);
        }
    }
}


void test_tsetnet(std::shared_ptr<TSetNet> snet, int multigpu, int batchsize, 
                  std::vector<std::vector<float>>& xtest, std::vector<std::vector<float>>& ytest_full, std::vector<std::string>& testbinfiles,
                     TrackingPerformanceStats& trPSt,  float& ap, float& perfct,  float&successrate,
                  std::vector<int>& worst_idx, std::string metric_learning_method, bool showprogress)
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
    
    int indim = snet->input_dim();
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

    float thr = snet->thr().item<float>();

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
        
        //determine time of the last frame
        auto lastftimes = std::get<0>(xtns.view({m,-1,indim}).slice(2,0,1).max(1));          
        
        torch::Tensor out_mask;
        auto out = snet->forward_mask(xtns, out_mask);
        //auto embd_n_mask = multigpu > 0 ? torch::nn::parallel::data_parallel(snet, xtns) : snet->forward(xtns);
        //auto out = snet->detach_mask(embd_n_mask, out_mask);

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
            std::vector<int> lastfindxs;
            std::set<int> lastf_labels;
            for (int j=0; j< s; j++)
            {
                dismat.at<float>(j,j) = 0;
                for(int k =j+1; k<s; k++)
                {
                    float d = 0.5*(dist_access[i][mapx[j]][mapx[k]] + dist_access[i][mapx[k]][mapx[j]]);

                    dismat.at<float>(j,k) = dismat.at<float>(k,j) = d;

                    bool wrong_class = false;
                    if(d<=thr && batch_ytest[i][mapx[j]] != batch_ytest[i][mapx[k]])
                    {                        
                        //Nfp++;                     
                        trPSt.false_positive_pairs++;
                        wrong_class = true;
                    }
                    else if(d>thr && batch_ytest[i][mapx[j]] == batch_ytest[i][mapx[k]])
                    {                        
                        //Nfn++;         
                        trPSt.false_negative_pairs++;
                        wrong_class = true;
                    }
                    
                    if(wrong_class)
                    {
                        //Nerr++;
                        local_err++;                                                
                    }                                        
                    
                    //nc++;
                    trPSt.nobjpairs++;
                    
                    if(batch_ytest[i][mapx[j]] == batch_ytest[i][mapx[k]])
                    {
                        trPSt.groundtruth_postive_pairs++;
                    }
                }
                
                //determine the objects in the last frame
                if (batch_xtest[i][mapx[j]*indim] == lastftimes[i].item<float>())
                {                    
                    lastfindxs.push_back(j);
                    lastf_labels.insert(batch_ytest[i][mapx[j]]);
                }
            }
            
            //compute last frame querry  errors
            int correct_detects = 0, nclass_err = 0, ndeclared = 0;
            for (int j=0; j< s; j++)
            {
                double dmin = 1000;
                int kmin=-1;
                for(auto& k : lastfindxs)
                {
                    if (dismat.at<float>(j,k) < dmin)
                    {
                        dmin = dismat.at<float>(j,k);
                        kmin = k;
                    }
                }
                
                int gtlab = batch_ytest[i][mapx[j]];
                int target_label = lastf_labels.find(gtlab) == lastf_labels.end() ? -1 : gtlab;
                int declares_label = dmin < thr ? batch_ytest[i][mapx[kmin]] : -1;
                       
                if(target_label != declares_label)
                {
                    nclass_err++;
                }
                
                if (declares_label >=0)
                {
                    ndeclared++;
                    
                    if(target_label == declares_label)
                    {
                        correct_detects++;
                    }
                }                                                                                   
            }
            //Nclass_err += nclass_err;  
            //Nsmpl += s;
            trPSt.nobj += s;
            trPSt.lastframeclass_error += nclass_err; 
            
            loc_errs.push_back(local_err);
            worst_idx.push_back(n0+i);

            if(local_err==0)
            {
                nsuccess++;
            }
            nscenes++;

            //compute average precision
            update_mAP(dismat, batch_ytest[i], mapx, sap, nperfct, nap);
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

    ap = 100.0*sap/nap;
    //std::cout << "apg:" << ap << std::endl;
    perfct = 100.0*nperfct/nap;
    //std::cout << "perfct=" << perfct << std::endl;
    
    //qclasserr = 100.0*Nclass_err/Nsmpl;

    successrate = 100.0*nsuccess/nscenes;
}

std::shared_ptr<torch::optim::Optimizer> create_optimizer(std::shared_ptr<torch::nn::Module> snet, float learning_rate, std::string Optim)
{    
    if (Optim == "Adam")
    {
        return std::shared_ptr<torch::optim::Optimizer>(new 
                torch::optim::Adam (snet->parameters(),torch::optim::AdamOptions(learning_rate).betas(std::make_tuple(0.9, 0.999))) );
    }
    else
    {
        return std::shared_ptr<torch::optim::Optimizer>(new
                torch::optim::SGD (snet->parameters(), torch::optim::SGDOptions(learning_rate).momentum(0.5)) );
    }        
}

bool change_learning_rate(std::shared_ptr<torch::optim::Optimizer> optimizer, float& learning_rate, std::string Optim)
{
    if (Optim == "Adam")
    {
        for (auto &group : optimizer->param_groups())
        {
            if(group.has_options())
            {
                auto &options = static_cast<torch::optim::AdamOptions &>(group.options());                
                options.lr(learning_rate);
                learning_rate = options.lr();
                return true;
            }
        }
    }
    else
    {
        for (auto &group : optimizer->param_groups())
        {
            if(group.has_options())
            {
                auto &options = static_cast<torch::optim::SGDOptions &>(group.options());
                //options.lr(options.lr() * (1.0 - rate));
                options.lr(learning_rate);
                learning_rate = options.lr();
                return true;
            }
        }
    }
    
    return false;
}

at::Tensor DiceLoss(at::Tensor scores, at::Tensor targets, double smooth=0.1);

void traintracksetnet(QJsonObject root)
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
    get_parameter_json(root, "batchsize", batchsize);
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
    
    std::shared_ptr<TSetNet> snet;

    std::string init_modelfile;
    get_parameter_json(root, "init_modelfile", init_modelfile);
    int start_iter = -1;
    get_parameter_json(root, "start_iter", start_iter);
    
    if(start_iter==-1)
    {
        if(init_modelfile.length()>0)
        {
            QJsonObject parms;
            snet = createTSetNet(netmodel, root);
            loadTSetNet(init_modelfile, snet, parms, false);
            std::cout << "model loaded from " << init_modelfile << std::endl;
        }
        else
        {
            snet = createTSetNet(netmodel, root);
        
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
        loadTSetNet(init_modelfile, snet, parms);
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
    get_parameter_json(evalparms, "maxocclength", opt.maxocclength);
    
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
        flog << "    iter       avloss           pair error        rec          prec          1 - map     querry error       success\n";

        std::cout << "testing...\n";        
        TrackingPerformanceStats trPSt;
        float ap, perfct, successrate;
        std::vector<int> worst_idx;
        test_tsetnet(snet, multigpu, batchsize, xtest, ytest, testbinfiles, trPSt, ap, perfct, successrate, 
                     worst_idx, metric_learning_method, true);
        float test_err = 100*trPSt.pair_assigment_error();
        float pair_recall = 100*trPSt.pair_recall();
        float pair_prec = 100*trPSt.pair_precision();
        float qclasserr = 100*trPSt.lastframe_querry_error();
        std::cout << "test error = " << test_err << " rec=" << pair_recall << " prec=" << pair_prec 
            << " map=" << ap << " success=" << successrate << std::endl;

        flog << std::setw(10) << batch_idx << std::setw(15) << avloss << std::setw(15) << test_err
             << std::setw(15) << pair_recall << std::setw(15) << pair_prec << std::setw(15) << 100 - ap 
            << std::setw(15) << qclasserr << std::setw(15) << successrate;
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

    for(int it=0; it <maxiters; it++)
    {
        //snet->train();

        int naccum = 0;
        float loss_accum = 0;
        float loss_dis_accum = 0, loss_v_accum=0, loss_resid_accum=0;
        clock_t t_old = clock();

        for(auto& batch : *train_loader)
        {
            snet->train();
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
            at::Tensor out_mask;
            //auto out = snet->detach_mask(embd_n_mask, out_mask);
            auto out = snet->forward_mask(data, out_mask);
            //std::cout << "out_mask=" << out_mask[1].view({1,-1}) << std::endl;
            //std::cout << "out size=" << out.sizes() << std::endl;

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

            at::Tensor loss_dis, loss_v, loss_resid;
            std::vector<at::Tensor> dis_vec,  v_loss_vec, resid_vec;
            std::stringstream ssextra;

            for(int u = 0; u < nb; u++)
            {
                //std::cout << "u=" << u << std::endl;
                auto non_neg_s = non_neg.slice(0, u, u+1).squeeze(0);
                //auto data_s = data.slice(0, u, u+1).squeeze(0).view({-1,3});
                auto out_s = out.slice(0, u, u+1).squeeze(0);
                auto lab_s = lab.slice(0, u, u+1).squeeze(0);
                auto gt_v_s = gt_vxy.slice(0, u, u+1).squeeze(0);
                auto gt_x0_s = gt_xy0.slice(0, u, u+1).squeeze(0);
                //std::cout << non_neg_s.sizes()  << std::endl;
                auto pos_idx = torch::nonzero_numpy(non_neg_s)[0];            //indexes of data samples
                //std::cout << "out_s size " << out_s.sizes()  << std::endl;

                //data_s = data_s.index(pos_idx);
                gt_v_s = gt_v_s.index(pos_idx);
                gt_x0_s = gt_x0_s.index(pos_idx);
                out_s = out_s.index(pos_idx);
                lab_s = lab_s.index(pos_idx);

                int n = pos_idx.numel();

                if(n<=1) continue;

                //std::cout << "gt_v_s size=" << gt_v_s.sizes() << std::endl;
                //std::cout << "out_s size=" << out_s.sizes() << std::endl;
                //std::cout << "data_s size=" << data_s.sizes() << std::endl;

                torch::Tensor err_dis;          //distance error

                if(metric_learning_method == "Naive")
                {
                    auto out_dist = 2*torch::sigmoid(torch::cdist(out_s, out_s)) - 1;  //pair-wise distances

                    auto labrep = lab_s.repeat({1, n});
                    auto lab_diff = (labrep != (labrep.t()));
                    //std::cout << "labdiff\n=" << lab_diff << std::endl;

                     err_dis = torch::mse_loss(out_dist, lab_diff.to(torch::kFloat));
                }
                else if(metric_learning_method=="Contrastive")
                {
                    auto out_dist = torch::cdist(out_s, out_s);
                    auto labrep = lab_s.repeat({1, n});

                    const float marg = 1;
                    auto err = torch::where(labrep != (labrep.t()),fp_weight*torch::relu(snet->thr() + 0.5*marg - out_dist), torch::relu(out_dist - snet->thr() + 0.5*marg));
                    //std::cout << "err size=" << err.sizes() << std::endl;
                    if (u==0) ssextra << "thr=" << std::setw(6) << std::setprecision(4) << snet->thr().item<float>();
                    err_dis = err.mean() + torch::relu(0.5*marg - snet->thr());
                }
                else if(metric_learning_method == "DiceLoss")
                {
                    auto segmap = torch::sigmoid( torch::cdist(out_s, out_s) - snet->thr() );  //pair-wise distances

                    auto labrep = lab_s.repeat({1, n});
                    auto lab_diff = (labrep != (labrep.t()));
                    //std::cout << "labdiff\n=" << lab_diff << std::endl;
                    if (u==0) ssextra << "thr=" << std::setw(6) << std::setprecision(4) << snet->thr().item<float>();
                    err_dis =  DiceLoss(segmap, lab_diff.to(torch::kFloat));
                }
                else if(metric_learning_method=="SVM")
                {
                    auto out_dist = torch::cdist(out_s, out_s);
                    auto labrep = lab_s.repeat({1, n});

                    auto err = torch::where(labrep != (labrep.t()),fp_weight*torch::relu(snet->thr() + 0.5*snet->marg() - out_dist), torch::relu(out_dist - snet->thr() + 0.5*snet->marg()));
                    if (u==0) ssextra << "thr=" << std::setw(6) << std::setprecision(4) << snet->thr().item<float>()
                        << " marg=" << std::setw(6) << std::setprecision(4) << snet->marg().item<float>();
                    err_dis = err.mean() + torch::relu(0.5*snet->marg() - snet->thr()) - 0.01*snet->marg()
                        + torch::relu(0.01-snet->marg()) + torch::relu(snet->marg() - 1.5);
                }
                else if(metric_learning_method=="Semihard")
                {
                    const float marg = 1;
                    if (u==0) ssextra << "thr=" << std::setw(6) << std::setprecision(4) << snet->thr().item<float>();
                    err_dis = semihard_triplet_loss(out_s, lab_s, snet->thr(), marg, fp_weight);
                }
                else if(metric_learning_method == "FisherLoss")
                {
                    err_dis = 100*fisher_loss(out_s, lab_s);
                }
                else if(metric_learning_method=="proxy_nca")
                {
                    const float marg = 1;
                    if (u==0) ssextra << "thr=" << std::setw(6) << std::setprecision(4) << snet->thr().item<float>();
                    err_dis = proxy_nca_loss(out_s, lab_s, snet->thr(), marg, fp_weight);
                }
                else if(metric_learning_method=="kmedoid_loss")
                {
                    const float marg = 1;
                    if (u==0) ssextra << "thr=" << std::setw(6) << std::setprecision(4) << snet->thr().item<float>();
                    err_dis = kmedoid_loss(out_s, lab_s, snet->thr(), marg, fp_weight);
                }
                else if(metric_learning_method=="kmean_loss")
                {
                    const float marg = 1;
                    if (u==0) ssextra << "thr=" << std::setw(6) << std::setprecision(4) << snet->thr().item<float>();
                    err_dis = kmean_loss(out_s, lab_s, snet->thr(), marg, fp_weight);
                }

                //std::cout << "err_dis=\n" << err_dis << std::endl;
                dis_vec.push_back(err_dis.view({1}));

                if(v_loss_weight>0)
                {
                    auto out_v = out_s.slice(1,0,2);
                    auto v_loss_s = torch::mse_loss(out_v, gt_v_s);

                    auto out_x0 = out_s.slice(1,2,4);
                    auto x0_loss_s = torch::mse_loss(out_x0, gt_x0_s/1200);

                    v_loss_vec.push_back(v_loss_s.view({1}));
                    resid_vec.push_back(x0_loss_s.view({1}));
                }
            }

            if(dis_vec.empty())
            {
                continue;
            }

            loss_dis = torch::cat(dis_vec).mean();

            at::Tensor loss;
            if(v_loss_weight > 0)
            {
                loss_v = torch::cat(v_loss_vec).mean();
                loss_resid = torch::cat(resid_vec).mean();

                loss = loss_dis + v_loss_weight* loss_v+ resid_weight*loss_resid;

                loss_dis_accum += loss_dis.template item<float>()/accum_grad_steps;
                loss_v_accum += loss_v.template item<float>()/accum_grad_steps;
                loss_resid_accum += loss_resid.template item<float>()/accum_grad_steps;
            }
            else
            {
                loss = loss_dis;
            }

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

                if(v_loss_weight>0)
                {
                    ssextra << "loss_v:" << std::setprecision(4) << loss_v_accum<< " resid:" << std::setprecision(4) << loss_resid_accum;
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
                    float ap, perfct, successrate;
                    std::vector<int> worst_idx;
                    test_tsetnet(snet, multigpu, batchsize, xtest, ytest, testbinfiles, trPSt, ap, perfct, successrate, 
                                 worst_idx, metric_learning_method, true);
                    float test_err = 100*trPSt.pair_assigment_error();
                    float pair_recall = 100*trPSt.pair_recall();
                    float pair_prec = 100*trPSt.pair_precision();
                    float qclasserr = 100*trPSt.lastframe_querry_error();
                    std::cout << "test error = " << test_err << " rec=" << pair_recall << " prec=" << pair_prec 
                        << " map=" << ap << " querry err=" << qclasserr << " success=" << successrate << std::endl;                   

                    std::ofstream flog(log_file, std::ofstream::out | std::ofstream::app);
                    flog << std::setw(10) << batch_idx << std::setw(15) << avloss << std::setw(15) << test_err
                         << std::setw(15) << pair_recall << std::setw(15) << pair_prec << std::setw(15) << 100 - ap 
                         << std::setw(15) << qclasserr << std::setw(15) << successrate;

                    if(test_err < test_err_min)
                    {
                        test_err_min = test_err;
                        //torch::save(snet, ss.str());
                        saveTSetNet(best_model_file, snet, trainparms);

                        std::cout << "best model saved\n";
                        flog << "       best model saved";
                        noimprovements = 0;
                    }
                    else
                    {
                        noimprovements++;
                    }

                    //torch::save(snet, ss.str());
                    saveTSetNet(lastest_model_file, snet, trainparms);

                    if(noimprovements > max_noimprovements)
                    {
                        //torch::load(snet, backup_dir + "/" + "best_model.pt");
                        try
                        {
                            QJsonObject parms;
                            loadTSetNet(best_model_file, snet, parms, false);      //create_newmodel= false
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
                        loadTSetNet(best_model_file, snet, parms);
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

                optimizer->zero_grad();
                naccum = 0;
                loss_accum = 0;
                loss_dis_accum = loss_v_accum = loss_resid_accum = 0;
            }
        }
    }
}