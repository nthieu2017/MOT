#include "kmedoid.h"

/* input:
 *  dys: matrix of pairwise distances
 *  rmax: maximum radius of a cluster (which will be CHANGED after completion)
 *  kk = max number of clusters (which will also be changed)

 *  returned:
 *  i2c_map[i]: cluster index for data point i
 *  kk: actual number of cluster
 *  m2o[k]: index of the representative of the cluster k
 *  rmax: actual maximum radius of the clusters
 */

int kmedoid(cv::Mat dys, std::vector<int>& i2c_map, int &kk, std::vector<int>& m2o, double &rmax)
{
    double r;
    int nbest,kbest;

    int nn = dys.rows;
    std::vector<double> dysma(nn), dysmb(nn), beter(nn);
    std::vector<int> nrepr(nn), o2m(nn);

    i2c_map.resize(nn);

    double s = 0;                            //computes max distance between any point pair
    for(int j = 0; j< nn; j++)
    {
        for(int ja=j+1; ja<nn; ja++)
        {
            if( s < dys.at<double>(j,ja))
            {
                s = dys.at<double>(j,ja);
            }
        }
    }

    //    BUILD   . dysma[j] - distance from the j-th point to the nearest medoid
    int nny = 0;
    for(int j=0;j<nn;j++)
    {
        nrepr[j] = 0;                        //flag that point j is selected to be a medoid. We start with an empty set of medoids
        dysma[j] = 1.1*s + 1;
    }

    do
    {
        int nmax;
        for(int ja=0; ja<nn; ja++)
            if(nrepr[ja]==0)
            {
                beter[ja] = 0;               //for every unselected point ja, compute the gain in the cost function if the point was selected as medoid
                for(int j=0; j<nn; j++)
                {
                    double cmd = dysma[j] - dys.at<double>(j,ja);
                    if(cmd > 0.0) beter[ja] = beter[ja] + cmd;
                }
            }
        
        //now select the point with max gain
        double ammax = 0;
        for(int ja=0; ja<nn; ja++)
        {            
            if(nrepr[ja]==0)
            {
                if(beter[ja]>=ammax)
                {
                    ammax = beter[ja];
                    nmax = ja;
                }
            }
        }
        
        //and mark it as a medoid
        nrepr[nmax] = 1;  	// nmax-th component becomes a medoid
        nny++;
        //textout("nny=",nny,"\n");
        
        //compute the max of point-to-medoid distances
        r=0;
        for(int j=0;j<nn;j++)
        {
            if(dys.at<double>(j,nmax) < dysma[j] )
            {
                dysma[j] = dys.at<double>(j,nmax);
                i2c_map[j] = nmax;
            }
            if(dysma[j] > r) r = dysma[j];
        }
        
        //and continue until either a given number of clusters is achieved or all points are within a distance rmax from its nearest medoid 

    } while(nny != kk && r > rmax);

    kk = nny;
    rmax = r;

    //std::cout << "start swapping\n";

    double sky = 0;
    for(int j=0; j< nn; j++) sky += dysma[j];
    //fprintf(stdout,"Result of BUILD : Average dissimilarity = %f\n",sky/nn);

    //Once an initial clustering is determined, in the second stage, we optimize the cost function by swapping between medoid and non-medoid points 
    
    // SWAP	. dysmb[j] - distance from j-th point to the second nearest medoid

    if(kk>1)
    {
        for(;;)
        {
            for(int j=0; j<nn; j++)
            {
                dysma[j] = 1.1*s + 1;
                dysmb[j] = 1.1*s + 1;
                for(int ja=0;ja<nn;ja++)
                {
                    if(nrepr[ja]!=0)
                        if(dys.at<double>(j,ja)<dysma[j])
                        {
                            dysmb[j] = dysma[j];
                            dysma[j] = dys.at<double>(j,ja);
                            i2c_map[j] = ja;
                        }
                        else
                            if(dys.at<double>(j,ja)<dysmb[j]) dysmb[j] = dys.at<double>(j,ja);
                }
            }

            double dzsky = 1.0;
            for(int k=0; k<nn; k++)
            {
                if(nrepr[k]!=1)
                {
                    for(int ja=0; ja<nn; ja++)
                    {
                        if(nrepr[ja]!=0)
                        {
                            double dz=0;
                            for(int j=0;j<nn;j++)
                            {
                                if(dys.at<double>(ja,j)==dysma[j])
                                {
                                    double small = dysmb[j];
                                    if(dys.at<double>(k,j)<small) small = dys.at<double>(k,j);
                                    dz += -dysma[j] + small;
                                }
                                else
                                    if(dys.at<double>(k,j)<dysma[j])
                                    {
                                        dz += -dysma[j] + dys.at<double>(k,j);
                                    }
                            }
                            if(dz<dzsky)
                            {
                                dzsky = dz;
                                kbest = k;
                                nbest = ja;
                            }
                        }
                    }
                }
            }

            //std::cout << "dzsky=" << (float)dzsky << std::endl;
            if(dzsky>=0) break;

            nrepr[kbest] = 1;
            nrepr[nbest] = 0;
            sky += dzsky;
        }
    }
    //std::cout << "Result of SWAP : Average dissimilarity = " << sky/nn << std::endl;

    m2o.clear();
    for(int j=0,ja=0; j<nn; j++)
    {
        if(nrepr[j]==1)
        {
            o2m[j] = ja;
            m2o.push_back(j);

            ja++;
        }
    }

    for(int j=0; j<nn; j++) i2c_map[j] = o2m[i2c_map[j]];


    return 0;
}
