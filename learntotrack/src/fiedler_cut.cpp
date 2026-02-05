#include "fiedler_cut.h"
#include "graph_connected_components.h"

static double get_cluster_diameter(cv::Mat dys, const std::vector<size_t>& idx)
{
    int n = idx.size();
    double dmax = 0;
    for(int i=0; i<n; i++)
        for(int j=i+1; j<n ; j++)
        {
            if(dmax < dys.at<double>(idx[i],idx[j]))
            {
                dmax = dys.at<double>(idx[i],idx[j]);
            }
        }

    return dmax;
}

static double get_hausdorff(cv::Mat dys, const std::vector<size_t>& idx1, const std::vector<size_t>& idx2)
{
    double dmin = dys.at<double>(idx1[0], idx2[0]);
    for(auto & i1: idx1)
    {
        for(auto & i2: idx2)
        {
            if(dmin > dys.at<double>(i1,i2))
            {
                dmin = dys.at<double>(i1,i2);
            }
        }
    }
    
    return dmin;
}

cv::Mat graph_laplacian(cv::Mat W_adj, int normalize, std::vector<double>& Dinvsqrt, double eps)
{
    //computes degree matrix
    const int n = W_adj.rows;
    std::vector<double> D(n);
    for(int i=0 ; i< n; i++)
    {
        double s = 0;
        for(int j=0; j< n; j++)
        {
            s += W_adj.at<double>(i,j);
        }
        D[i] = s;
    }

    //computes the Laplacian L = D - W
    cv::Mat L(n, n, CV_64F);
    for(int i=0 ; i< n; i++)
    {
        for(int j=0; j< n; j++)
        {
            L.at<double>(i,j) = - W_adj.at<double>(i,j);
        }
        L.at<double>(i,i) += D[i];
    }

    //normalized Laplacian: D^{-1/2}*L*D^{-1/2}
    Dinvsqrt.resize(n);    //D^{-1/2}
    if(normalize)
    {
        for(int i=0 ; i< n; i++)
        {
            Dinvsqrt[i] = 1./sqrt((D[i] + eps));
        }
        for(int i=0 ; i< n; i++)
        {
            for(int j=0; j< n; j++)
            {
                L.at<double>(i,j) *= Dinvsqrt[i]*Dinvsqrt[j];
            }
        }
    }

    return L;
}

//compute the Fiedler vector from a graph adjacency matrix
void fiedler_vector(cv::Mat W_adj, std::vector<double>& fiedler_vec, int normalize, double eps = 1e-15)
{
    const int n = W_adj.rows;

    std::vector<double> Dinvsqrt;
    cv::Mat L = graph_laplacian(W_adj, normalize, Dinvsqrt, eps);

    //compute eigenvectors of the graph Laplacian
    cv::Mat eigenVals, eigenVecs;
    cv::eigen(L, eigenVals, eigenVecs);

    //and select the second smallest eigenvector
    //std::cout << eigenVals << std::endl;
    //std::cout << "Fiedler=\n";
    fiedler_vec.resize(n);
    for(int j=0; j< n; j++)
    {
        fiedler_vec[j] = eigenVecs.at<double>(n-2, j);
        //std::cout <<  fiedler_vec[j] << ", ";
    }
    if(normalize)
    {
        for(int j=0; j< n; j++)
        {
            fiedler_vec[j] *= Dinvsqrt[j];
        }
    }
    //std::cout << std::endl;
}

//if normalize = 0: unnormalized
//if normalize = 1: Shi & Malik 2001
//if normalize = 2: Ng, Jordan, and Weiss (2002)
void graph_eigenvectors(cv::Mat W_adj, cv::Mat& KeigenVals, cv::Mat& KeigenVecs, int K, int normalize, double eps)
{
    const int n = W_adj.rows;

    std::vector<double> Dinvsqrt;
    cv::Mat L = graph_laplacian(W_adj, normalize, Dinvsqrt, eps);

    //compute eigenvectors
    cv::Mat eigenVals, eigenVecs;
    cv::eigen(L, eigenVals, eigenVecs);

    KeigenVecs = cv::Mat(K, n, CV_64F);
    KeigenVals = cv::Mat(K, 1, CV_64F);

    for(int i=0; i<K; i++)
    {
        KeigenVals.at<double>(i) = eigenVals.at<double>(n - i);

        for(int j=0; j<n; j++)
        {
            KeigenVecs.at<double>(i, j) = eigenVecs.at<double>(n-i, j);
        }
    }

    if(normalize==2)
    {
        for(int j=0; j<n; j++)
        {
            double s = 0;
            for(int i=0; i<K; i++)
            {
                s += KeigenVecs.at<double>(i, j)*KeigenVecs.at<double>(i, j);
            }

            s = sqrt(s);

            for(int i=0; i<K; i++)
            {
                KeigenVecs.at<double>(i, j) /= s;
            }
        }
    }
    else if(normalize==1)
    {
        for(int i=0; i<K; i++)
        {
            for(int j=0; j< n; j++)
            {
                KeigenVecs.at<double>(i, j) *= Dinvsqrt[j];
            }
        }
    }

}

cv::Mat dis2adj_invert(cv::Mat dys, const double dmax)
{
    const int n = dys.rows;

    cv::Mat W_adj = cv::Mat::zeros(n, n, CV_64F);

    for(int i=0 ; i< n; i++)
    {
        for(int j=i+1; j< n; j++)
        {
            if(dys.at<double>(i,j) < dmax)
            {
                W_adj.at<double>(i,j) = dmax - dys.at<double>(i,j);
            }

            W_adj.at<double>(j,i) = W_adj.at<double>(i,j);
        }
    }

    return W_adj;
}

// input:
//      adjac: weighted adjacency matrix
// the code will split the data into two clusters based on the value of the elements in the Fiedler vector
//Q: the negative entries specify the undesirable links between the corresponding nodes.
//if Q is specified , the algorithm will find the cut along the Fiedler that maximizes the total number of undesirable links between the two clusters
void fiedler_cut2(cv::Mat W_adj, std::vector<double>& fiedler_vec, std::vector<int>& i2c_map, int &kk, double fiedler_thr, int normalize, cv::Mat Q=cv::Mat())
{
    //compute the Fiedler vector
    const int n = W_adj.rows;
    fiedler_vector(W_adj, fiedler_vec, normalize);

    //and use the elements of this vector to parition the graph
    
    //perform a cut into 2 clusters using k-means
    kk = 2;
    i2c_map.resize(n, 0);

    if(fiedler_thr>=0)
    {
        int nmax = 0, nmin =  0;
        for(int j=0; j< n; j++)
        {
            if(fiedler_vec[j] >fiedler_thr)
            {
                //all elements higher than the threshold are grouped into one cluster
                i2c_map[j] = 0;
                nmax++;
            }
            else
            {
                //and the rest are put into another 
                i2c_map[j] = 1;
                nmin++;
            }
        }

        if(nmax==0 || nmin==0)
        {
            kk = 1;
            for(int j=0; j< n; j++) i2c_map[j] = 0;
        }
    }
    else
    {
        //sort the elements of the Fiedler vector
        std::vector<int> sort_idx(n);
        for(int j=0; j< n; j++) sort_idx[j] = j;
        std::sort(sort_idx.begin(), sort_idx.end(),
                  [&fiedler_vec](size_t i1, size_t i2) {return fiedler_vec[i1] < fiedler_vec[i2];});

        //and determine where to cut
        
        std::vector<double> sumvar(n-1);          //computes the sum of within-cluster variances for each possible cut
        double m1 = 0, s1 = 0;
        double m2 = 0, s2 = 0;
        
        std::vector<int> ncuts(n-1);              //in case Q is specified, count the number of cannot-link pairs between the two clusters 
        int ncutmax = -1;
        int ncut = 0;
        
        for(int j=0; j<n; j++)
        {
            double x = fiedler_vec[sort_idx[j]];
            m2 += x;
            s2 += x*x;
        }
        for(int i=0; i<n-1; i++)
        {
            if(!Q.empty())
            {
                //if Q is specified, count the total number of cannot-links between the two clusters if we cut at i
                
                //by adding to the count the number of cannot-links with the second cluster 
                for(int k=i+1; k< n; k++)
                {
                    if(Q.at<schar>(sort_idx[i], sort_idx[k]) < 0)
                    {
                        ncut++;
                    }
                }

                //and substract the number of cannot-links within the first cluster
                for(int j=0; j< i; j++)
                {
                    if(Q.at<schar>(sort_idx[j], sort_idx[i]) < 0)
                    {
                        ncut--;
                    }
                }
            }

            double x = fiedler_vec[sort_idx[i]];
            m1 += x;
            s1 += x*x;
            m2 -= x;
            s2 -= x*x;

            sumvar[i] = s1 - m1*m1/(i+1) + s2 - m2*m2/(n-i-1);

            ncuts[i] = ncut;

            if(ncut > ncutmax)
            {
                ncutmax = ncut;
            }
        }

        std::vector<int> imaxset;
        for(int i=0; i<n-1; i++)
        {
            if(ncuts[i]==ncutmax)
            {
                imaxset.push_back(i);
            }
        }

        int imax = imaxset[0];                     //the position that provides with the minimum sum of within-cluster variances
        double sumvarmin = sumvar[imax];
        for(int i=1; i< imaxset.size(); i++)
        {
            if(sumvar[imaxset[i]] < sumvarmin)
            {
                sumvarmin = sumvar[imaxset[i]];
                imax = imaxset[i];
            }
        }

        for(int i=0; i<n; i++)
        {
            i2c_map[sort_idx[i]] = i<=imax ? 0 : 1;
        }
    }
}


// input:
//      dys: distance matrix. Distances that are greater than rmax are treated as non-adjacent
//      the algorithm will perform binary splits until the hausdorff distance between the clusters exceeds rmax
//      fiedler_thr: threshold on the Fiedler vector,
//                   if fiedler_thr<0, a threshold is automatically estimated by k-means with k=2
//      kk: max number of clusters, returns the actual number of clusters
//      dmax: points with distance > dmax are not allowed to be in one cluster (as long as the number of clusters < kmax)
void fiedler_cut(cv::Mat dys, std::vector<int>& i2c_map, int &kk, double rmax, double fiedler_thr, int normalize, double dmax)
{
    const int kmax = kk;
        
    i2c_map.resize(dys.rows);
    
    //find connected components first
    std::vector<int> i2cc;
    int numcc  = graph_connected_components(dys, i2cc, rmax);    
    
    std::vector<std::vector<size_t>> ccidxs(numcc);
    
    std::vector < int >::iterator itr;
    //std::cout << "Total number of components: " << numcc << std::endl;
    for (itr = i2cc.begin(); itr != i2cc.end(); ++itr)
    {
        ccidxs[*itr].push_back(itr - i2cc.begin());
        //std::cout << "Vertex " << itr - i2cc.begin() << " is in component " << *itr << std::endl;
    }
    //std::cout << std::endl;       

    std::vector<std::vector<size_t>> clusters_accepted;
    
    if(kmax < numcc)
    {
        clusters_accepted.resize(kmax);
        int c = 0;
        while(c < numcc)
        {
            for(int i=0; i<kmax && c < numcc; i++)
            {
                if(clusters_accepted[i].size() < dys.rows/(float)kmax)
                {
                    for(auto &j : ccidxs[c])
                    {
                        clusters_accepted[i].push_back(j);
                    }
                    c++;
                }
            }
        }
    }
    else if(dmax <=0)
    {
        clusters_accepted = ccidxs;
    }
    else
    {
        std::list<std::vector<size_t>> queu;
        
        //find the connected components that need to be broken further
        
        for(int c=0; c < numcc; c++)
        {            
            queu.push_back(ccidxs[c]);
        }

        while(!queu.empty())
        {        
            std::vector<size_t> current_idx = queu.front();
            queu.pop_front();

            //std::cout << "q=" << queu.size() << " accepted=" << clusters_accepted.size() << std::endl;
            if(current_idx.size()==1 || (queu.size() + clusters_accepted.size() + 1 >= kmax))
            {
                clusters_accepted.push_back(current_idx);
                continue;
            }

            //std::cout << "diameter=" << get_cluster_diameter(dys, current_idx) << std::endl;
            if(get_cluster_diameter(dys, current_idx) < dmax)
            {
                clusters_accepted.push_back(current_idx);
                continue;
            }

            int n = current_idx.size();        

            cv::Mat W_adj = cv::Mat::zeros(n, n, CV_64F);        

            for(int i=0 ; i< n; i++)
            {
                for(int j=i+1; j< n; j++)
                {
                    int ki = current_idx[i];
                    int kj = current_idx[j];

                    if(dys.at<double>(ki,kj) < rmax)
                    {
                        W_adj.at<double>(i,j) = rmax - dys.at<double>(ki,kj);
                    }

                    W_adj.at<double>(j,i) = W_adj.at<double>(i,j);
                }
            }

            std::vector<double> fiedler_vec;
            std::vector<int> i2c_sub;
            int kk_sub;
            fiedler_cut2(W_adj, fiedler_vec, i2c_sub, kk_sub, fiedler_thr, normalize);

            if(kk_sub < 2)
            {
                clusters_accepted.push_back(current_idx);
                //dcmax.push_back(current_dmax);
                continue;
            }
            else
            {
                std::vector<size_t> idx1, idx2;

                for (size_t i = 0; i < n; ++i)
                {
                    if (i2c_sub[i]==0)
                    {
                        idx1.push_back(current_idx[i]);
                    }
                    else
                    {
                        idx2.push_back(current_idx[i]);
                    }
                }
                
                //std::cout << "split clusters: idx1: " << idx1.size() << "  idx2:" << idx2.size() << std::endl << std::endl;
                queu.push_back(idx1);
                queu.push_back(idx2);                
            }
        }
    }

    kk = clusters_accepted.size();

    for(int c=0; c<kk ; c++)
    {
        //std::cout << "c=" << c << ": " <<std::endl;
        for (auto & i : clusters_accepted[c])
        {
            //std::cout << i << " ";
            i2c_map[i] = c;
        }

        //std::cout << std::endl;
        //std::cout << "dmax=" << dcmax[c] << std::endl;
    }    

}