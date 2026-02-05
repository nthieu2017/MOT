#include "stoer_wagner.h"
#include <boost/graph/graph_traits.hpp>
#include <boost/graph/adjacency_list.hpp>
#include <boost/graph/stoer_wagner_min_cut.hpp>
#include "graph_connected_components.h"

typedef boost::property<boost::edge_weight_t, double> EdgeWeight;
typedef boost::adjacency_list<boost::listS, boost::vecS, boost::undirectedS, boost::no_property, EdgeWeight> UndirectedGraph;
typedef boost::graph_traits<UndirectedGraph>::edge_iterator edge_iterator;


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

// In each iteration, the Stoer-Wagner algorithm performs a minimum cut.
//A cut is a partition of the vertices of a graph into two non-empty, disjoint subsets. 
//A minimum cut is a cut for which the size or weight of the cut is not larger than the size of any other cut.
//For an unweighted graph, the minimum cut would simply be the cut with the least edges. 
//For a weighted graph, the sum of all edges' weight on the cut determines whether it is a minimum cut.
//
//rmax: 2 vertexs are considered connected if distance < rmax
//binary splits continue until the hausdorff distance between the clusters exceeds rmax 
//dmax: max allowed distance between two vertexes withon a cluster
//      if dmax <0, no upper limit is applied
//      kk: max number of clusters, returns the actual number of clusters
int stoer_wagner(cv::Mat dys, std::vector<int>& i2c_map, int &kk, double rmax, double dmax)
{       
    const int kmax = kk;
        
    i2c_map.resize(dys.rows);
    
    //find connected components first
    std::vector<int> i2cc;
    int numcc  = graph_connected_components(dys, i2cc, rmax);    
    
    std::vector<std::vector<size_t>> ccidxs(numcc);
    
    std::vector < int >::iterator itr;
    //std::cout << "Total number of components: " << numcc << " kmax:" << kmax << std::endl;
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
                
        //int cnt = 0;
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

            //std::cout << "current_idx = ";
            //for(auto &i : current_idx)
            //{
            //    std::cout << i << " ";
            //}        


            //cut current indexes into to 2 new subsets
            int n = current_idx.size();
            UndirectedGraph G(n);

            for(int i=0; i<n; i++)
                for(int j=i+1; j<n ; j++)
                {
                    int ki = current_idx[i];
                    int kj = current_idx[j];

                    if(dys.at<double>(ki,kj) < rmax)
                    {
                        //2 vertexs are considered connected if distance < rmax
                        boost::add_edge(i, j, rmax - dys.at<double>(ki,kj), G);
                    }   
                    else if (dys.at<double>(ki,kj) > dmax)
                    {
                        //on the otherhand, 2 vertexes are not allowed to merged if their distance > dmax
                        boost::add_edge(i, j, -10000, G);
                    }
                }

            //boost::property_map<UndirectedGraph, boost::edge_weight_t>::type EdgeWeightMap = get(boost::edge_weight_t(), G);

            //std::pair<edge_iterator, edge_iterator> edgePair;
            //for (edgePair = boost::edges(G); edgePair.first != edgePair.second; ++edgePair.first)
            //{
            //    std::cout << *edgePair.first << " " << EdgeWeightMap[*edgePair.first] << std::endl;
            //}

            // define a property map, `parities`, that will store a boolean value for
            // each vertex. Vertices that have the same parity after
            // `stoer_wagner_min_cut` runs are on the same side of the min-cut.
            BOOST_AUTO(parities, boost::make_one_bit_color_map(num_vertices(G), get(boost::vertex_index, G)));

            //std::cout << "num of vertexes=" << num_vertices(G) << std::endl;

            // run the Stoer-Wagner algorithm to obtain the min-cut weight. `parities`
            // is also filled in.
            auto w = boost::stoer_wagner_min_cut(G, get(boost::edge_weight, G), boost::parity_map(parities));

            //std::cout << "The min-cut weight of G is " << w << ".\n";
            std::vector<size_t> idx1, idx2;

            for (size_t i = 0; i < num_vertices(G); ++i)
            {
                if (get(parities, i))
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

            //if(cnt++==3) exit(0);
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

    return 0;
}

template<class T>
std::pair<int, std::vector<int>> SWglobalMinCut(std::vector<std::vector<T>> adjmat) 
{
    std::pair<T, std::vector<int>> best = {INT_MAX, {}};          //weight, set of points
    int n = adjmat.size();
    std::vector<std::vector<int>> co(n);                            //set of merged points
    for (int i = 0; i < n; i++) co[i] = {i};
    for (int ph = 1; ph < n; ph++) 
    {
        std::vector<T> w = adjmat[0];
        size_t s = 0, t = 0;
        for (int it = 0; it < n - ph; it++) 
        { 
            // O(V^2) -> O(E log V) with prio. queue
            w[t] = INT_MIN;
            s = t, t = std::max_element(w.begin(), w.end()) - w.begin();
            for (int i = 0; i < n; i++) w[i] += adjmat[t][i];
        }
        best = std::min(best, {w[t] - adjmat[t][t], co[t]});
        co[s].insert(co[s].end(), co[t].begin(), co[t].end());
        for (int i = 0; i < n; i++) adjmat[s][i] += adjmat[t][i];
        for (int i = 0; i < n; i++) adjmat[i][s] = adjmat[s][i];
        adjmat[0][t] = INT_MIN;
    }
    return best;
}

int stoer_wagner_3(cv::Mat dys, std::vector<int>& i2c_map, int &kk, double rmax, double dmax)
{
    const int kmax = kk;
    
    std::list<std::vector<size_t>> queu;

    i2c_map.resize(dys.rows);

    std::vector<size_t> start_idx;
    for(int i=0; i< dys.rows; i++) start_idx.push_back(i);

    std::vector<std::vector<size_t>> clusters_accepted;
    //std::vector<double> dcmax;

    queu.push_back(start_idx);

    //int cnt = 0;

    while(!queu.empty())
    {
        std::vector<size_t> current_idx = queu.front();
        queu.pop_front();
        
        if(current_idx.size()==1 || queu.size() + clusters_accepted.size() >= kmax - 1)
        {
            clusters_accepted.push_back(current_idx);
            continue;
        }

        
        //std::cout << "current_idx = ";
        //for(auto &i : current_idx)
        //{
        //    std::cout << i << " ";
        //}        
        

        //cut current indexes into to 2 new subsets
        int n = current_idx.size();
        std::vector<std::vector<double>> adjmat(n);
        
        for(int i=0; i<n; i++) adjmat[i].resize(n, 0);

        for(int i=0; i<n; i++)
            for(int j=i+1; j<n ; j++)
            {
                int ki = current_idx[i];
                int kj = current_idx[j];

                if(dys.at<double>(ki,kj) < rmax)
                {
                    //2 vertexs are considered connected if distance < rmax
                    adjmat[i][j] = rmax - dys.at<double>(ki,kj);
                }
                else if (dmax > 0 && dys.at<double>(ki,kj) > dmax)
                {
                    //on the otherhand, 2 vertexes are not allowed to merged if their distance > dmax
                    adjmat[i][j] = -10000;
                }
                adjmat[j][i] = adjmat[i][j];
            }
        
        std::pair<double, std::vector<int>> w = SWglobalMinCut<double>(adjmat) ;

        std::cout << "The min-cut weight of G is " << w.first << ".\n";
        std::vector<size_t> idx1, idx2;
        std::vector<int> parities(n,0);
        for (auto & i:  w.second)
        {
            parities[i] = 1;
        }

        for (size_t i = 0; i < n; ++i)
        {
            if (parities[i])
            {
                idx1.push_back(current_idx[i]);
            }
            else
            {
                idx2.push_back(current_idx[i]);
            }
        }
        
        double dmin = get_hausdorff(dys, idx1, idx2);
        
        bool large_cluster = false;
        if(dmax>0)
        {
            //std::cout << "dmax=" << dmax << " " << get_cluster_diameter(dys, current_idx) << std::endl;
            large_cluster = get_cluster_diameter(dys, current_idx) > dmax;
        }
        
        bool split_further = (dmin > rmax || large_cluster) && (queu.size() + clusters_accepted.size() + 1 < kmax); 

        if(split_further)
        {
            //std::cout << "split clusters: idx1: " << idx1.size() << "  idx2:" << idx2.size() << std::endl << std::endl;

            queu.push_back(idx1);
            queu.push_back(idx2);
        }
        else
        {
            clusters_accepted.push_back(current_idx);
            continue;
        }

        //if(cnt++==3) exit(0);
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


    return 0;
}