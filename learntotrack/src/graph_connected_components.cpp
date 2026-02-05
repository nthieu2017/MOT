#include "graph_connected_components.h"
#include <boost/graph/adjacency_list.hpp>
#include <boost/graph/connected_components.hpp>

typedef boost::adjacency_list<boost::vecS, boost::vecS, boost::undirectedS> UnweightedUndirectedGraph;

int graph_connected_components(cv::Mat dys, std::vector<int>& i2c_map, double rmax)
{
    int n = dys.rows;
    UnweightedUndirectedGraph Gunw(n);
    for(int i=0; i<n; i++)
        for(int j=i+1; j<n ; j++)
        {
            if(dys.at<double>(i,j) < rmax)
            {
                boost::add_edge(i, j, Gunw);
            }
        }

    i2c_map.resize(n);
    int num = boost::connected_components(Gunw, boost::make_iterator_property_map(i2c_map.begin(), get(boost::vertex_index, Gunw), i2c_map[0]));
    return num;
}