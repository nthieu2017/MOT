#include "kmeansclst.h"

static double dvec_distance(double *a1, double *a2, int dim)
{
    double d = 0;
    for(int i=0; i<dim; i++) 
    {
        double tmp = a1[i] - a2[i];
        d += tmp*tmp;
    }
    return sqrt(d);
}

static int ddistance_compare(double *v1, double *v2, const int dim, const double th, double &d)
{
	double th2 = th*th;
	double e = 0;
	for(int i=0; i<dim; i++)
	{
		double x = v1[i] - v2[i];
		e += x*x;
		if(e>=th2)
		{
			return 0;
		}
	}
	d = sqrt(e);
	return 1;
}
/*********************************************************************/
/*
 * k-means clustering algorithm 
 * x : matrix whose rows that the vectors to group 
 * dmin : minimum distance between clusters, less than which clusters will be merged. Ignored when dmin=-1
 * newn: desired number of clusters when dmin = -1
 OUTPUT:
 * i2c_map :  index of the cluster to which a vector belongs 
 * newn : updated number of clusters 
 * cnters   : returned vector-clusters
 * csize:   returned cluster sizes
 * dmin : minimum distance between clusters
 * tol: threshold for error decrease
 */

void kmeansclst(cv::Mat x, std::vector<int>& i2c_map, int &newn, cv::Mat& cnters, std::vector<int>& csize, std::vector<int>& nearsmpl,
        double dmin, double tol, const int nitmax)
{
    int n = x.rows;
    int dim = x.cols;
    
    cv::Mat newc = cv::Mat(n,dim, CV_64F);
    cnters = cv::Mat(n,dim, CV_64F);
    i2c_map.resize(n);
    int mc;

    if(dmin>0)
    {
        mc = n;
        //initiate initial clusters each containing a single input vector 
        for(long int i=0; i<mc; i++)
        {
            for(long int k=0; k<dim; k++) cnters.at<double>(i,k) = x.at<double>(i,k);
            csize[i] = 1;
        }
        
        //mearging centers within distance dmin
        int foun=1;
        long int cn = n;
        while(foun)
        {
            foun = 0;
            double vmin = 10e20;
            long int imin =-1, jmin;
            
            for(long int i=0; i<mc; i++)
            {
                for(long int j=i+1; j<mc; j++)
                {
                    if(csize[i]>0 && csize[j]>0 )
                    {
                        double d = dvec_distance(cnters.ptr<double>(i),cnters.ptr<double>(j),dim);
                        if(d < vmin || imin==-1)
                        {
                            vmin = d; imin = i; jmin = j;
                        }
                    }
                }
            }
            
            if( (vmin < dmin && newn<=0) || (newn>0 && cn > newn) )
            {
                foun = 1;
                cn--;
                /* merging ci to cj */
                int si = csize[imin];
                int sj = csize[jmin];
                csize[imin] = 0;
                csize[jmin] = si + sj;
                for(int k=0; k<dim; k++)
                {
                    cnters.at<double>(jmin,k) = (cnters.at<double>(jmin,k)*sj + cnters.at<double>(imin,k)*si)/(si+sj);
                }
            }
        }
        
        //remove empty clusters 
        newn = 0;
        for(long int i=0; i<mc; i++) 
        {
            if(csize[i]>0)
            {                
                for(int k=0; k<dim; k++) newc.at<double>(newn,k) = cnters.at<double>(i,k);
                newn++;
            }
        }
        mc = newn ;
        for(long int i=0; i<mc; i++) 
        {
            for(int k=0; k<dim; k++) cnters.at<double>(i,k) = newc.at<double>(i,k);
        }
    }
    else
    {
        mc = newn;
    }
    
    int ncchange = 1;							//flags of change in the number of clusters
    std::vector<int> clschanged(mc);  			//flags of change of each cluster center
    for(int i=0; i<mc; i++) clschanged[i] = 1;
    for(long int i=0; i<n; i++) i2c_map[i] = 0;
    
    int contin = 1;
    double eold = 1.0e30;
    int nit = 0;
    while(contin)
    {
        contin = 0;
        
        //initialize new cluster centers
        for(int i=0; i<mc; i++) 
        {
            for(int k=0; k<dim; k++) newc.at<double>(i,k) = 0;
            csize[i] = 0;											//cluster size
        }
        
        double e = 0;														//cost function
        for(long int i=0; i<n; i++)
        {
            //for each point
            int jm;                                //closest cluster index
            double dm;                             //distance to the closest cluster
            if(ncchange>0 || clschanged[i2c_map[i]]==1)
            {
                //if there was changes in either the number of clusters or the cluster that this point belongs to
                //recalculate distance to all clusters
                jm = 0;													//closest cluster index
                //determine the closest cluster
                dm = dvec_distance(x.ptr<double>(i),cnters.ptr<double>(0),dim);
                for(int j=1;j<mc;j++)
                {
                    double d;
                    if(ddistance_compare(x.ptr<double>(i), cnters.ptr<double>(j), dim, dm, d)==1)
                    { 
                        dm = d;
                        jm=j; 
                    }
                }
            }
            else
            {
                //recalculate the distance to only clusters that changed
                jm = i2c_map[i];
                dm = dvec_distance(x.ptr<double>(i),cnters.ptr<double>(jm),dim);
                for(int j=0; j<mc;j++)
                {
                    if(clschanged[j]==1)
                    {
                        double d;
                        if(ddistance_compare(x.ptr<double>(i), cnters.ptr<double>(j), dim, dm, d)==1)
                        { 
                            dm = d;
                            jm=j; 
                        }
                    }
                }
                //printf("saved\n");
            }
            //std::cout << "dm=" << dm << "\n";
            e += dm*dm;
            i2c_map[i] = jm;                 //update the cluster membership
            
            //update cluster centers
            for(int k=0; k<dim; k++) newc.at<double>(jm,k) += x.at<double>(i,k);
            csize[jm]++;
        }
        //std::cout << "mc=" << mc << std::endl;
        //std::cout << "e=" << sqrt(e) << std::endl;
        
        if(eold - e > tol || ++nit>nitmax) contin = 1;
        eold = e;
        
        ncchange = 0;									//number of empty clusters
        //update cluster centers
        for(int i=0; i<mc;i++) 
        {
            if( csize[i]> 0 )
            {
                for(int k=0; k<dim; k++) newc.at<double>(i,k) /= csize[i];
            }
            else ncchange++;
        }
        
        //merging close clusters
        if(dmin>0) 
        {
            for(int i=0; i<mc && !contin ;i++)
                for(int j=i+1;j<mc && !contin ;j++)
                {
                    if(csize[i]>0 && csize[j]>0 )
                    {
                        if(dvec_distance(newc.ptr<double>(i),newc.ptr<double>(j),dim) < dmin)
                        {
                            contin = 1;
                            /* merging ci to cj */
                            int si = csize[i]; 
                            int sj = csize[j];
                            csize[i] = 0;
                            csize[j] = si + sj;
                            for(int k=0; k<dim; k++)
                            {
                                newc.at<double>(j,k) = (newc.at<double>(j,k)*sj + newc.at<double>(i,k)*si)/(si+sj);
                            }
                            ncchange++;
                        }
                    }
                }
        }
        
                
        //copy newc to cnters and renumber the clusters
        if(ncchange>0)
        {
            newn = 0;
            for(int i=0; i<mc; i++) if(csize[i]>0)
            {                
                for(int k=0; k<dim;k++) cnters.at<double>(newn,k) = newc.at<double>(i,k);
                newn++;
            }
            mc = newn ;
        }
        else
        {
            for(int i=0; i<mc;i++)
            {
                clschanged[i] = 0;						//monitor if cluster i was changed
                for(int k=0; k<dim;k++) 
                    if(cnters.at<double>(i,k) != newc.at<double>(i,k))
                    {
                        cnters.at<double>(i,k) = newc.at<double>(i,k);
                        clschanged[i] = 1;
                    }
            }
        }
        
    }
    
    std::vector<double> dcm(mc);
    for(int j=0; j<mc;j++) csize[j] = 0;
    
    //creating the cluster map
    for(long int i=0; i<n;i++)
    {
        int jm;                                //closest cluster index
        double dm;                             //distance to the closest cluster
        if(ncchange>0 || clschanged[i2c_map[i]]==1)
        {
            //if there was changes in either the number of clusters or the cluster that this point belongs to
            //recalculate distance to all clusters
            jm = 0;													//closest cluster index
            //determine the closest cluster
            dm = dvec_distance(x.ptr<double>(i),cnters.ptr<double>(0),dim);
            for(int j=1;j<mc;j++)
            {
                double d;
                if(ddistance_compare(x.ptr<double>(i), cnters.ptr<double>(j), dim, dm, d)==1)
                { 
                    dm = d;
                    jm=j; 
                }
            }
        }
        else
        {
            //recalculate the distance to only clusters that changed
            jm = i2c_map[i];
            dm = dvec_distance(x.ptr<double>(i),cnters.ptr<double>(jm),dim);
            for(int j=0; j<mc;j++)
            {
                if(clschanged[j]==1)
                {
                    double d;
                    if(ddistance_compare(x.ptr<double>(i), cnters.ptr<double>(j), dim, dm, d)==1)
                    { 
                        dm = d;
                        jm=j; 
                    }
                }
            }
            //printf("saved\n");
        }
        
        i2c_map[i] = jm;
        csize[jm]++;
        
        if(csize[jm]==1 || dcm[jm]>dm)
        {
            dcm[jm] = dm;
            nearsmpl[jm] = i;
        }
    }     
}

void kmeansclst(cv::Mat x, std::vector<int>& i2c_map, int &newn, cv::Mat& cnters, 
        double dmin, double tol, const int nitmax)
{
    std::vector<int> csize, nearsmpl;
    if(dmin>0)
    {
        csize.resize(x.rows);
        nearsmpl.resize(x.rows);
    }
    else
    {
        csize.resize(newn);
        nearsmpl.resize(newn);
	}

	kmeansclst(x, i2c_map, newn, cnters, csize, nearsmpl, dmin, tol, nitmax);
}

void cvhierarchicalClustering(cv::Mat x, std::vector<int>& i2c_map, double dmin)
{
    
}