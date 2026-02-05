#include "average_precision.h"
#include <iostream>

double computeAP(std::vector<int>& imids, std::vector<int>& dindx, int qID)
{
    //imids: ids of all images in database
    //dindx: indexes of retrieved images.
    //qID: id of query image

    //int nobjmax = 10;      //max number of groundtruth objects in the database to consider
    int tp = 0;
    std::vector<double> prec;
    for(int i=1; i< dindx.size(); i++)
    {
        if(imids[dindx[i]] == qID )
        {
            tp++;
            prec.push_back( tp/(double)i);
            //std::cout << "tp=" << tp << " prec=" << prec[tp-1] << " rcall=" << tp/7.0 << std::endl;
        }

        //if(tp==nobjmax) break;
    }

    double tpmax = tp;
    //std::cout << "tpmax=" << tpmax << std::endl;
    if(tpmax==0)
    {
        std::cout << "compute Average Precision error: no groundtruth objects\n";
        return 1;
    }
    else
    {
        double nextrcall = 1;
        double precmax = prec[prec.size()-1];
        double ap = 0;
        int apcnt = 0;

        for(int i= prec.size()-1; i>=-1; i--)
        {
            double rcall = (i+1)/tpmax;

            while(rcall <= nextrcall)
            {
                //std::cout << "precmax=" << precmax << " tp=" << i+1 << " rcall=" << rcall << " nextrcall=" << nextrcall << std::endl;
                ap += precmax;
                apcnt++;
                nextrcall -= 1.0/tpmax;
            }

            if(nextrcall<0) break;

            if(i>=0 && precmax < prec[i])
            {
                precmax = prec[i];
            }
        }

        ap /= apcnt;

        return ap;
    }
}

std::vector<bool> RecallAtK(std::vector<int>& imids, std::vector<int>& dindx, int qID, std::vector<int>& kvec)
{
    std::vector<bool> rk(kvec.size());
    for(int j=0; j<kvec.size(); j++) rk[j] = false;

    int kmax = kvec.back();

    for(int i=1; i< dindx.size() && i<kmax; i++)
    {
        if(imids[dindx[i]] == qID )
        {
            for(int j=0; j< kvec.size(); j++)
                if(i <= kvec[j])
                {
                    for(int k=j; k< kvec.size(); k++) rk[k] = true;
                    return rk;
                }
        }
    }

    return  rk;
}
