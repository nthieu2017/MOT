#ifndef SIAMESE_MODEL_H
#define SIAMESE_MODEL_H


#include <torch/torch.h>
//#include "torchvision/models/resnet.h"
#include "mresnet.h"

#include "resnetv2.h"

void torchvision_normalize(at::Tensor& img_tensor);

struct SiameseNet : public virtual torch::nn::Module
{
    virtual torch::Tensor forward_one(torch::Tensor x)=0;

    virtual torch::Tensor sim(torch::Tensor x1, torch::Tensor x2)
    {
        auto out1 = forward_one(x1);
        auto out2 = forward_one(x2);

        auto xout = embedded_sim(out1, out2);

        return xout;
    }

    virtual torch::Tensor embedded_sim(torch::Tensor emb1, torch::Tensor emb2) = 0;

    virtual std::string modelname() = 0;
    
    virtual int embedded_dim()
    {
        return 128;
    }

    virtual int in_width()
    {
        return 105;
    }
    virtual int in_height()
    {
        return 105;
    }
    
    virtual void load_pretrained(std::string filename)
    {
    
    }

    virtual bool has_uncertainty()
    {
        return false;
    }

    virtual float uncertainty(torch::Tensor)
    {
        return 0;
    }

    virtual bool multiboxes()
    {
        return false;
    }
};


struct smResNet50 : public SiameseNet
{
    smResNet50(int _dim=128);

    virtual std::string modelname()
    {        
        if(dim==128)
        {
            return "smResNet50";
        }
        else
        {            
            return "smResNet50_" + std::to_string(dim); 
        }
    }
    
    virtual int embedded_dim()
    {
        return dim;
    }

    virtual int in_width()
    {
        return 224;
    }
    virtual int in_height()
    {
        return 224;
    }

    virtual torch::Tensor forward_one(torch::Tensor x);
    virtual torch::Tensor embedded_sim(torch::Tensor emb1, torch::Tensor emb2);  
    virtual void load_pretrained(std::string filename);

    torch::nn::Linear linear1;

    mvision::models::ResNet50 basenet;
    bool use_pretrained = true;
    int dim;
};


//////////////////////////////////////////////////////////////////////////////////

struct smResNet50u : public smResNet50
{
    smResNet50u(bool _uncertain = false);

    virtual std::string modelname()
    {
        return "smResNet50u";
    }

    virtual torch::Tensor embedded_sim(torch::Tensor emb1, torch::Tensor emb2);
    virtual torch::Tensor forward_one(torch::Tensor img_tensor);

    virtual bool has_uncertainty()
    {
        return true;
    }

    virtual float uncertainty(torch::Tensor);
    virtual void load_pretrained(std::string filename);

    bool uncertainty_mode = false;

    torch::nn::Linear linear2;
};

//////////////////////////////////////////////////////////////////////////

struct mbResNet50 : public SiameseNet
{
    mbResNet50(int _dim=128);

    virtual std::string modelname()
    {
        if(dim==128)
        {
            return "mbResNet50";
        }
        else
        {            
            return "mbResNet50_" + std::to_string(dim); 
        }
    }
    
    virtual int embedded_dim()
    {
        return dim;
    }

    virtual int in_width()
    {
        return 224;
    }
    virtual int in_height()
    {
        return 224;
    }
    
    virtual bool multiboxes()
    {
        return true;
    }

    virtual torch::Tensor forward_one(torch::Tensor x);
    virtual torch::Tensor embedded_sim(torch::Tensor emb1, torch::Tensor emb2);  
    virtual void load_pretrained(std::string filename);

    mvision::models::ResNet50 basenet;
    torch::nn::Linear linear1;
    bool use_pretrained = true;
    
    int dim;
};

//////////////////////////////////////////////////////////////////////////

struct mbResNet50V2: public SiameseNet
{
    mbResNet50V2(int _dim=128);
    
    virtual std::string modelname()
    {                
        if(dim==128)
        {
            return "mbResNet50V2";
        }
        else
        {            
            return "mbResNet50V2_" + std::to_string(dim); 
        }
    }
    
    virtual int embedded_dim()
    {
        return dim;
    }
    
    virtual int in_width()
    {
        return 448;
    }
    virtual int in_height()
    {
        return 448;
    }
    
    virtual bool multiboxes()
    {
        return true;
    }

    virtual torch::Tensor forward_one(torch::Tensor x);
    virtual torch::Tensor embedded_sim(torch::Tensor emb1, torch::Tensor emb2);  
    virtual void load_pretrained(std::string filename);

    PIM::ResNetV2 basenet{nullptr};
    torch::nn::Linear linear1;
    bool use_pretrained = true;
    
    int dim;
};

//////////////////////////////////////////////////////////////////////////

struct smJitScript : public SiameseNet
{
    smJitScript(std::string filename, int _dim, int _width, int _height);
    
    virtual std::string modelname()
    {
        return "smJitScript";
    }
    
    virtual int in_width()
    {
        return width;
    }
    virtual int in_height()
    {
        return height;
    }   
    
    virtual int embedded_dim()
    {
        return dim;
    }
    
    int width, height, dim;
    torch::jit::script::Module net;
    
    virtual torch::Tensor forward_one(torch::Tensor x);
    virtual torch::Tensor embedded_sim(torch::Tensor emb1, torch::Tensor emb2);  
};




#endif // SIAMESE_MODEL_H