#ifndef CONFNET_H
#define CONFNET_H

#include "tsetnet.h"

struct ConfNet : public UnifiedEncoder
{
    ConfNet(int _d=140, int _num_encode_layers=12, int _indim=3) :
        UnifiedEncoder(PRENORM, _d, _num_encode_layers, _indim)
    {
        //disthr = 50*torch::ones(1).to(torch::kFloat);
    }
    
    virtual torch::Tensor forward_conf(torch::Tensor x, torch::Tensor& conf_map, torch::Tensor &x_mask)
    {        
        auto trialout = _trialnet->forward_mask(x, x_mask);
        
        torch::Tensor conf_mask;
        auto confout = forward_mask(x, conf_mask);
                        
        //conf_map = torch::cdist(confout, confout).clamp(0) - thr();
        conf_map = torch::matmul(trialout, confout.permute({0,2,1}) );
        conf_map = 0.05*(conf_map + conf_map.transpose(1,2)) + disthr;
        //std::cout << "conf_map:" << conf_map.sizes() << std::endl;
        //exit(0);
        
        return trialout;
    }
    
    std::shared_ptr<TSetNet> trialnet() const
    {
        return _trialnet;
    }        
    
    std::shared_ptr<TSetNet> _trialnet;
};



std::shared_ptr<ConfNet> createConfNet(std::string netmodel, QJsonObject& io_parms);
int loadConfNet(std::string model_path, std::shared_ptr<ConfNet>& snet, QJsonObject& parms, bool create_newmodel = true);

void trainconfnet(QJsonObject root);

#endif