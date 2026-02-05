#ifndef TSENET_H
#define TSENET_H

#include <torch/torch.h>
#include <QJsonObject>
#include "ad_utils.h"
#include <torch/script.h>

struct  TSetNet : public virtual torch::nn::Module
{
    virtual torch::Tensor forward_mask(torch::Tensor x, torch::Tensor &x_mask) = 0;
    virtual int dim() const = 0;
    virtual int input_dim() const = 0;

    virtual torch::Tensor forward(torch::Tensor x)
    {
        torch::Tensor x_mask;        
        auto out = forward_mask(x, x_mask);
        //std::cout << "mask size:" << x_mask.sizes() << std::endl;
        //std::cout << "out size:" << out.sizes() << std::endl;
        auto embd_n_mask = torch::cat({x_mask.unsqueeze(2), out}, 2);
        //std::cout << "embd_n_mask size:" << embd_n_mask.sizes() << std::endl;        
        return embd_n_mask;
    }
    
    virtual torch::Tensor detach_mask(torch::Tensor embd_n_mask, torch::Tensor &x_mask)
    {
        x_mask = embd_n_mask.slice(2, 0, 1).squeeze(2);
        auto emb = embd_n_mask.slice(2, 1, embd_n_mask.size(2));
        //std::cout << "mask size:" << x_mask.sizes() << std::endl;
        //std::cout << "emb size:" << emb.sizes() << std::endl;
        return emb;
    }
    
    virtual torch::Tensor thr() const
    {
        return 0.5*torch::exp(disthr);
    }
    
    virtual torch::Tensor marg() const
    {
        return _marg;
    }
    
    at::Tensor disthr, _marg;
    
    virtual void load_pretrained_app(std::string filename)
    {                     
    }
};

struct tsJitScript : public TSetNet
{
    tsJitScript(std::string filename, int _d_model, int _indim, float _thr);
       
    
    virtual int dim() const
    {
        return d_model;
    }

    virtual int input_dim() const
    {
        return indim;
    }
    
    virtual torch::Tensor thr() const
    {
        return disthr;
    }
    
    virtual torch::Tensor forward_mask(torch::Tensor x, torch::Tensor &x_mask);

    int64_t d_model, indim;
    torch::jit::script::Module net;
};


enum{PRENORM, POSTNORM, LAYERSCALE};

struct UnifiedEncoderLayer : public torch::nn::Cloneable<UnifiedEncoderLayer>
{
    UnifiedEncoderLayer(int _d_model, int _feed_forward_dim, int _nhead, float _drpout, int _tfmode=PRENORM):
        d_model(_d_model),
        feed_forward_dim(_feed_forward_dim), nhead(_nhead), drpout(_drpout),
        tfmode(_tfmode)
    {
        reset();
    }

    // self-attention block
    at::Tensor _sa_block(const at::Tensor& x, const at::Tensor& attn_mask, const at::Tensor& key_padding_mask)
    {
        auto out = std::get<0>(self_attn->forward(x, x, x, key_padding_mask,false, attn_mask));
        return dropout1->forward(out);
    }

    // feed forward block
    at::Tensor _ff_block(const at::Tensor& x)
    {
        auto out = linear2->forward(dropout->forward(torch::relu(linear1->forward(x))));
        return dropout2->forward(out);
    }

    at::Tensor forward(
            const at::Tensor& src,
            const at::Tensor& src_mask = {},
            const at::Tensor& src_key_padding_mask = {})
    {
        auto x = src;
        if(tfmode == PRENORM)
        {
            x = x + _sa_block(norm1->forward(x), src_mask, src_key_padding_mask);
            x = x + _ff_block(norm2->forward(x));
        }
        else if(tfmode == POSTNORM)
        {
            x = norm1->forward(x*gamma1.view({1, d_model}).expand(x.sizes()) + _sa_block(x, src_mask, src_key_padding_mask));
            x = norm2->forward(x*gamma2.view({1, d_model}).expand(x.sizes()) + _ff_block(x));
        }
        else
        {            
            x = x + gamma1.view({1, d_model}).expand(x.sizes()) * _sa_block(norm1->forward(x), src_mask, src_key_padding_mask);
            x = x + gamma2.view({1, d_model}).expand(x.sizes()) * _ff_block(norm2->forward(x));
            //std::cout << "gamma1=" << gamma1.view({1, d_model}) << std::endl;
            //std::cout << "sa size:" << _sa_block(x, src_mask, src_key_padding_mask).sizes() << std::endl;                        
        }
        //else
        //{
        //    x = norm1->forward(x + _sa_block(x, src_mask, src_key_padding_mask));
        //    x = norm2->forward(x + _ff_block(x));
        //}

        return x;
    }

    //torch::nn::TransformerEncoderLayerOptions options;

    int64_t d_model;
    int feed_forward_dim, nhead;
    float drpout;

    /// self attention
    torch::nn::MultiheadAttention self_attn{nullptr};

    /// feedforward first linear layer
    torch::nn::Linear linear1{nullptr};

    /// feedforward dropout layer
    torch::nn::Dropout dropout{nullptr};

    /// feedforward second linear layer
    torch::nn::Linear linear2{nullptr};

    /// pre feedforward, normalization layer
    torch::nn::LayerNorm norm1{nullptr};
    /// post feedfastward, normalization layer
    torch::nn::LayerNorm norm2{nullptr};

    /// pre feedfastward, dropout layer
    torch::nn::Dropout dropout1{nullptr};
    /// post feedfastward, dropout layer
    torch::nn::Dropout dropout2{nullptr};

    int tfmode;
    at::Tensor gamma1, gamma2;

    void reset() override
    {
        self_attn = register_module("self_attn", torch::nn::MultiheadAttention(d_model, nhead));
        linear1 = register_module("linear1", torch::nn::Linear(d_model, feed_forward_dim));
        dropout = register_module("dropout", torch::nn::Dropout(drpout));
        linear2 = register_module("linear2", torch::nn::Linear(feed_forward_dim, d_model));
        norm1 = register_module("norm1", torch::nn::LayerNorm(torch::nn::LayerNormOptions({d_model})));
        norm2 = register_module("norm2", torch::nn::LayerNorm(torch::nn::LayerNormOptions({d_model})));
        dropout1 = register_module("dropout1", torch::nn::Dropout(drpout));
        dropout2 = register_module("dropout2", torch::nn::Dropout(drpout));

        const double init_value = 1;
        gamma1 = register_parameter("gamma1",torch::ones(d_model)*init_value);
        gamma2 = register_parameter("gamma2",torch::ones(d_model)*init_value);
    }
};

struct UnifiedEncoder : public TSetNet, public torch::nn::Cloneable<UnifiedEncoder>
{
    UnifiedEncoder(int _tfmode, int _d=140, int _num_encode_layers=12, int _indim=3, int _f=512, int _nhead=4, float _drpout=0.01) :
        tfmode(_tfmode),
        d_model(_d),indim(_indim), num_encode_layers(_num_encode_layers), feed_forward_dim(_f), nhead(_nhead), drpout(_drpout)
    {
        reset();
    }

    virtual torch::Tensor forward_mask(torch::Tensor x, torch::Tensor &x_mask)
    {
        int nb = x.size(0);
        auto input = x.view({nb, -1, indim});   //nb x nmax x indim
        int nmax = input.size(1);           //sequence length
        //std::cout << "input.size=" << input.sizes() << std::endl;
        //std::cout << input[1] << std::endl;

        auto x_data = input.permute({1, 0, 2});     //nmax x nb x indim
        //std::cout << "x_data size=" << x_data.sizes() << std::endl;
        x_data = x_data.reshape({-1,indim});
        //std::cout << x_data.view({nmax, nb, -1}).slice(1,0,1) << std::endl;
        x_data = fe->forward(x_data).view({nmax, nb, -1});      //nmax x nb x d_model

        //std::cout << "x_data size=" << x_data.sizes() << std::endl;
        x_mask = (input.slice(2, 0, 1) < 0).view({-1, nmax});   //nb x nmax
        //std::cout << "x_mask=" << x_mask[1].view({1, -1}) << std::endl;

        //auto enc_out = enc->forward(x_data, {}, x_mask);
        auto enc_out = x_data;
        for(int i=0; i< enc->size(); i++)
        {
            enc_out = enc->ptr<UnifiedEncoderLayer>(i)->forward(enc_out, {}, x_mask);
        }

        enc_out = norm_final->forward(enc_out);

        enc_out = enc_out.permute({1, 0, 2});
        //std::cout << "enc_out size=" << enc_out.sizes() << std::endl;
        //std::cout << "enc_out=" << enc_out.slice(1,0,1) << std::endl;
        //exit(0);

        return enc_out;
    }

    virtual int dim() const
    {
        return d_model;
    }

    virtual int input_dim() const
    {
        return indim;
    }

    int64_t d_model, indim;
    int num_encode_layers, feed_forward_dim, nhead;
    float drpout;
    torch::nn::ModuleList enc{nullptr};
    torch::nn::Linear fe{nullptr};
    torch::nn::LayerNorm norm_final{nullptr};
    int tfmode;

    virtual void reset() override
    {        
        fe = register_module("fe", torch::nn::Linear(indim,d_model));     
        enc = register_module("enc", torch::nn::ModuleList());
        norm_final = register_module("norm_final", torch::nn::LayerNorm(torch::nn::LayerNormOptions({d_model})));
        
        for(int i=0; i < num_encode_layers; i++)
        {
            //enc->push_back(torch::nn::TransformerEncoderLayer(torch::nn::TransformerEncoderLayerOptions(d_model,_nhead).dim_feedforward(_f)));
            enc->push_back(UnifiedEncoderLayer(d_model, feed_forward_dim, nhead, drpout, tfmode));
        }
        
        disthr = register_parameter("disthr",torch::zeros(1));
        _marg = register_parameter("_marg",torch::ones(1));                
    }
};

struct PreNormFuser : public UnifiedEncoder
{
    //TODO: make it clonable (including basnet)
    PreNormFuser(std::shared_ptr<TSetNet> _basenet,  int _d=140, int _num_encode_layers=12, int _indim=3):
        actual_indim(_indim),
        base_indim(_basenet->input_dim()),
        UnifiedEncoder(PRENORM, _d, _num_encode_layers, _indim - _basenet->input_dim() + _basenet->dim())
    {
        basenet = _basenet;
        basenet->eval();
    }
    
    virtual torch::Tensor forward_mask(torch::Tensor x, torch::Tensor &x_mask)
    {
        //std::cout << "x:" << x.sizes() << std::endl;
        int nb = x.size(0);
        auto input = x.view({nb, -1, actual_indim});   //nb x nmax x indim
        int nmax = input.size(1);           //sequence length
        
        auto baseinput = input.slice(2, 0, base_indim);             //nb x nmax x base_indim
        //std::cout << "baseinput:" << baseinput.sizes() << std::endl;
        auto baseoutput = basenet->forward_mask(baseinput, x_mask);   //nb x nmax x basenet->dim()
        //std::cout << "baseoutput:" << baseoutput.sizes() << std::endl;
        //std::cout << "baseoutput:" << baseoutput.square().sum({2}) << std::endl;
        auto extrainput = input.slice(2, base_indim, actual_indim);
        auto fusedinput = torch::cat({baseoutput, extrainput}, 2);
        //std::cout << "fusedinput:" << fusedinput.sizes() << std::endl;
        
        auto x_data = fusedinput.permute({1, 0, 2});     //nmax x nb x indim
        //std::cout << "x_data size=" << x_data.sizes() << std::endl;
        x_data = x_data.reshape({-1,indim});
        //std::cout << x_data.view({nmax, nb, -1}).slice(1,0,1) << std::endl;
        x_data = fe->forward(x_data).view({nmax, nb, -1});      //nmax x nb x d_model
        
        auto enc_out = x_data;
        for(int i=0; i< enc->size(); i++)
        {
            enc_out = enc->ptr<UnifiedEncoderLayer>(i)->forward(enc_out, {}, x_mask);
        }

        enc_out = norm_final->forward(enc_out);

        enc_out = enc_out.permute({1, 0, 2});
        //std::cout << "enc_out:" << enc_out.sizes() << std::endl;
        return enc_out;
    }
    
    virtual int input_dim() const
    {
        return actual_indim;
    }
    
    std::shared_ptr<TSetNet> basenet;
    int actual_indim;
    int base_indim;
};

struct PreNormAddOn : public UnifiedEncoder
{
    PreNormAddOn(std::shared_ptr<TSetNet> _basenet, int _num_encode_layers=12, int _addon_indim=128):
        actual_indim(_addon_indim + _basenet->input_dim()),
        base_indim(_basenet->input_dim()),
        addon_indim(_addon_indim),
        UnifiedEncoder(PRENORM, _basenet->dim(), _num_encode_layers, _addon_indim )
    {
        basenet = _basenet;
        basenet->eval();
    }
    
    virtual torch::Tensor forward_mask(torch::Tensor x, torch::Tensor &x_mask)
    {
        //std::cout << "x:" << x.sizes() << std::endl;
        int nb = x.size(0);
        auto input = x.view({nb, -1, actual_indim});   //nb x nmax x actual_indim
        int nmax = input.size(1);           //sequence length
        
        auto baseinput = input.slice(2, 0, base_indim);             //nb x nmax x base_indim
        //std::cout << "baseinput:" << baseinput.sizes() << std::endl;
        auto baseoutput = basenet->forward_mask(baseinput, x_mask);   //nb x nmax x d_model (basenet->dim() 
        //std::cout << "baseoutput:" << baseoutput.sizes() << std::endl;
        //std::cout << "baseoutput:" << baseoutput.square().sum({2}) << std::endl;
        auto addoninput = input.slice(2, base_indim, actual_indim);  //nb x nmax x addon_indim
        
        //passing the extra input through the model
        auto addon_data = addoninput.permute({1, 0, 2});     //nmax x nb x addon_indim
        //std::cout << "x_data size=" << x_data.sizes() << std::endl;
        addon_data = addon_data.reshape({-1,addon_indim});
        //std::cout << x_data.view({nmax, nb, -1}).slice(1,0,1) << std::endl;
        addon_data = fe->forward(addon_data).view({nmax, nb, -1});      //nmax x nb x d_model
                
        for(int i=0; i< enc->size(); i++)
        {
            addon_data = enc->ptr<UnifiedEncoderLayer>(i)->forward(addon_data, {}, x_mask);
        }
        
        auto enc_out = addon_data + baseoutput.permute({1, 0, 2});

        enc_out = norm_final->forward(enc_out);

        enc_out = enc_out.permute({1, 0, 2});
        //std::cout << "enc_out:" << enc_out.sizes() << std::endl;
        return enc_out;
    }
    
    virtual int input_dim() const
    {
        return actual_indim;
    }
    
    std::shared_ptr<TSetNet> basenet;
    int actual_indim;
    int base_indim, addon_indim;
};


struct ResBlockMaxPool : public torch::nn::Cloneable<ResBlockMaxPool>
{
    ResBlockMaxPool(int n_in, int n_out, int _sz) :
        nin(n_in), nout(n_out), sz(_sz)
    {
        reset();
    }
    virtual torch::Tensor forward(torch::Tensor x)
    {
        x = torch::relu(bn_0->forward(conv_0->forward(x)));
        auto res = x;
        x = torch::relu(bn_1->forward(conv_1->forward(x)));
        x = torch::relu(bn_2->forward(conv_2->forward(x)));
        x += res;

        x = torch::max_pool2d(x,2);

        return x;
    }

    torch::nn::Conv2d conv_0{nullptr}, conv_1{nullptr}, conv_2{nullptr};
    torch::nn::BatchNorm2d bn_0{nullptr}, bn_1{nullptr}, bn_2{nullptr};
    int nin, nout, sz;

    void reset() override
    {
        conv_0 = register_module("conv_0", torch::nn::Conv2d(torch::nn::Conv2dOptions(nin, nout, sz).padding(1)));
        bn_0 = register_module("bn_0", torch::nn::BatchNorm2d(torch::nn::BatchNorm2dOptions(nout).track_running_stats(false)));
        conv_1 = register_module("conv_1", torch::nn::Conv2d(torch::nn::Conv2dOptions(nout, nout, sz).padding(1)));
        bn_1 = register_module("bn_1", torch::nn::BatchNorm2d(torch::nn::BatchNorm2dOptions(nout).track_running_stats(false)));
        conv_2 = register_module("conv_2", torch::nn::Conv2d(torch::nn::Conv2dOptions(nout, nout, sz).padding(1)));
        bn_2 = register_module("bn_2", torch::nn::BatchNorm2d(torch::nn::BatchNorm2dOptions(nout).track_running_stats(false)));
    }
};

#include "mresnet.h"
#include <torch/nn/parallel/data_parallel.h>
struct TAppMot : public UnifiedEncoder
{
    // useapp = 1  : use real-time Siamese net features
    //        = 0  : all appearance features are set to zero
    //        = 2  : use precomputed appearance features
    //        = 3  : use randomly generated appearance features
    
    //usemot  = 1  : supply the provided time,x,y to the motion encoder to generate embeddings
    //        = 0  : replace the motion embeddings by zeros
    //        = 2  : replace the motion embeddings by random number
    TAppMot(int _useapp = 1, int _usemot = 1, bool _frozenmot=false, 
                    int _d=240, int _num_encode_layers=6, int _num_motionencode_layers=6,
                    int _motionindim=3, int _motionembedim = 100, int _smdim = 128,
                    int _fmot=512, int _nhead=4, float _drpout=0.01) :
        useapp(_useapp), usemot(_usemot), frozenmot(_frozenmot), motionindim(_motionindim), motionembedim(_motionembedim),
        motfc(_motionindim,_motionembedim), smdim(_smdim),
        norm_mot_enc(torch::nn::LayerNormOptions({_motionembedim})),
        UnifiedEncoder(PRENORM, _d, _num_encode_layers, _motionembedim + _smdim)
    {
        if(_useapp==1)
        {
            //compute Siamese net features in real-time, input is a 224x244 RGB image
            actual_indim = _motionindim + 224*224*3;
        }
        else if(_useapp==2)
        {
            //use precomputed appearance features
            actual_indim = _motionindim + _smdim;
        }
        else
        {
            actual_indim = _motionindim;
        }
        
        for(int i=0; i < _num_motionencode_layers; i++)
        {
            //enc->push_back(torch::nn::TransformerEncoderLayer(torch::nn::TransformerEncoderLayerOptions(d_model,_nhead).dim_feedforward(_f)));
            motenc->push_back(UnifiedEncoderLayer(_motionembedim, _fmot, _nhead, _drpout, PRENORM));
        }
        
        smnet = register_module("smnet", MsmResNet50(_smdim)); 
        register_module("motfc", motfc);
        register_module("motenc", motenc);        
        register_module("norm_mot_enc", norm_mot_enc);  
        
        if(_frozenmot)
        {
            for (auto& parameter : motfc->parameters()) 
            {
                parameter.requires_grad_(false);
            }
            for (auto& parameter : motenc->parameters()) 
            {
                parameter.requires_grad_(false);
            }
            for (auto& parameter : norm_mot_enc->parameters()) 
            {
                parameter.requires_grad_(false);
            }
            
        } 
    }

    virtual torch::Tensor forward_mask(torch::Tensor x, torch::Tensor &x_mask)
    {
        int nb = x.size(0);
        //std::cout << "x.size=" << x.sizes() << std::endl;
        auto input = x.view({nb, -1, actual_indim});   //nb x nmax x actual_indim
        int nmax = input.size(1);           //sequence length
        //std::cout << "input.size=" << input.sizes() << std::endl;
        //std::cout << input[1] << std::endl;
        
        //mask of negative times        
        x_mask = (input.slice(2, 0, 1) < 0).view({-1, nmax});   //nb x nmax
        //std::cout << "x_mask=" << x_mask[1].view({1, -1}) << std::endl;
        //std::cout << "x_mask=" << x_mask.sizes() << std::endl;
        
        auto x_mask1D = (x_mask == 0).view({-1});        
        auto pos_idx = torch::nonzero_numpy(x_mask1D)[0];                                 
        
        at::Tensor im_ft, mot_data;
        
        if(usemot == 1)
        {
            //get motion embbedings by passing through the encoder
            mot_data = input.slice(2, 0, motionindim);           //nb x nmax x 3
            //std::cout << "mot_data size=" << mot_data.sizes() << std::endl;
            mot_data = mot_data.permute({1, 0, 2});                   //nmax x nb x 3
            mot_data = mot_data.reshape({-1,motionindim});        
            mot_data = motfc->forward(mot_data).view({nmax, nb, -1});      //nmax x nb x motionembedim

            for(int i=0; i< motenc->size(); i++)
            {
                mot_data = motenc->ptr<UnifiedEncoderLayer>(i)->forward(mot_data, {}, x_mask);
            }
            mot_data = norm_mot_enc->forward(mot_data);                      //nmax x nb x motionembedim 
        }
        else if(usemot == 2)
        {
            //randomly generate fake motion embbedings
            mot_data = 2*torch::rand({nmax, nb, motionembedim}).to(torch::kFloat).cuda() - 1;
        }
        else
        {
            mot_data = torch::zeros({nmax, nb, motionembedim}).to(torch::kFloat).cuda();
        }
                
        
        if(useapp==1)
        {
            //compute Siamese net features in real-time,
            //get image embeddings
            auto im_data = input.slice(2, motionindim, actual_indim);   //nb x nmax x 150528
            im_data = im_data.view({-1, 3 ,224, 224});
            //std::cout << "im_data size=" << im_data.sizes() << std::endl;
            //auto imt = im_data.slice(0,0,1).view({3,224,224});        
            //cv::Mat im = tensor2im(imt);
            //cv::imwrite("imt.png", im);

            //std::cout << "pos_idx=" << pos_idx.numel() << std::endl;
            im_data = im_data.index(pos_idx);
            //std::cout << "im_data size=" << im_data.sizes() << std::endl;

            //auto im_ft_sub = smnet->forward_one(im_data);
            auto im_ft_sub = torch::nn::parallel::data_parallel(smnet, im_data);
            //std::cout << "im_ft_sub size=" << im_ft_sub.sizes() << std::endl;

            im_ft = torch::zeros({nb * nmax, smnet->embedded_dim()}).to(torch::kFloat).cuda();
            //std::cout << "im_fr grad=" << im_ft.requires_grad() << std::endl;
            im_ft = im_ft.index_put(pos_idx, im_ft_sub);
            //std::cout << "im_ft size=" << im_ft.sizes() << std::endl;
            //std::cout << "im_fr grad=" << im_ft.requires_grad() << std::endl;
            im_ft = im_ft.view({nb,nmax,-1});                          //nb x nxmax x 128
            //std::cout << "im_ft size=" << im_ft.sizes() << std::endl;
            im_ft = im_ft.permute({1, 0, 2});                          //nmax x nb x 128
        }       
        else if(useapp==2)
        {
            //use precomputed appearance features
            im_ft = input.slice(2, motionindim, motionindim + smdim);               //nb x nmax x smdim
            im_ft = im_ft.permute({1, 0, 2});                                       //nmax x nb x smdim
        }
        else if(useapp==3)
        {
            //randomly generate appearance features
            im_ft = 2*torch::rand({nmax, nb, smnet->embedded_dim()}).to(torch::kFloat).cuda() - 1;
        }
        else
        {
            im_ft = torch::zeros({nmax, nb, smnet->embedded_dim()}).to(torch::kFloat).cuda();
        }
        
        auto x_data = torch::cat({mot_data, im_ft}, 2);     //nmax x nb x actual_indim (motionembedim + 128)        
        //std::cout << "x_data size=" << x_data.sizes() << std::endl;
                                                
        x_data = x_data.reshape({-1,indim});
        //std::cout << x_data.view({nmax, nb, -1}).slice(1,0,1) << std::endl;arger size by setting the stride to 0
        x_data = fe->forward(x_data).view({nmax, nb, -1});      //nmax x nb x d_model

        //std::cout << "x_data size=" << x_data.sizes() << std::endl;
        
        //auto enc_out = enc->forward(x_data, {}, x_mask);
        auto enc_out = x_data;
        for(int i=0; i< enc->size(); i++)
        {
            enc_out = enc->ptr<UnifiedEncoderLayer>(i)->forward(enc_out, {}, x_mask);
        }

        enc_out = norm_final->forward(enc_out);

        //std::cout << "enc_out size=" << enc_out.sizes() << std::endl;
        //std::cout << "enc_out=" << enc_out.slice(1,0,1) << std::endl;
        //exit(0);
        
        enc_out = enc_out.permute({1, 0, 2});

        return enc_out;
    }

    virtual int dim() const
    {
        return d_model;
    }

    virtual int input_dim() const
    {
        return actual_indim;
    }
    
    virtual void load_pretrained_app(std::string filename)
    {        
        smnet->load_pretrained(filename);                
    }

    int actual_indim;
    
    int useapp, usemot;
    bool frozenmot;
    MsmResNet50 smnet;
    int smdim;
    
    int num_motionencode_layers;
    int motionindim;
    int motionembedim;
    
    torch::nn::ModuleList motenc;
    torch::nn::Linear motfc;
    torch::nn::LayerNorm norm_mot_enc;
};




struct NormFirstDecoderLayer : public torch::nn::Module
{
    NormFirstDecoderLayer(int _d_model, int _feed_forward_dim, int _nhead, float drpout):
        d_model(_d_model),
        self_attn(_d_model, _nhead),
        multihead_attn(_d_model, _nhead),
        linear1(_d_model, _feed_forward_dim),
        dropout(drpout),
        linear2(_feed_forward_dim, _d_model),
        norm1(torch::nn::LayerNormOptions({_d_model})),
        norm2(torch::nn::LayerNormOptions({_d_model})),
        norm3(torch::nn::LayerNormOptions({_d_model})),
        dropout1(drpout),
        dropout2(drpout),
        dropout3(drpout)
    {
        register_module("self_attn", self_attn);
        register_module("multihead_attn", multihead_attn);
        register_module("linear1", linear1);
        register_module("dropout", dropout);
        register_module("linear2", linear2);
        register_module("norm1", norm1);
        register_module("norm2", norm2);
        register_module("norm3", norm3);
        register_module("dropout1", dropout1);
        register_module("dropout2", dropout2);
        register_module("dropout3", dropout3);
    }

    // self-attention block
    at::Tensor _sa_block(const at::Tensor& x, const at::Tensor& attn_mask, const at::Tensor& key_padding_mask)
    {
        auto out = std::get<0>(self_attn->forward(x, x, x, key_padding_mask,false, attn_mask));
        return dropout1->forward(out);
    }

    // multihead attention block
    at::Tensor _mha_block(const at::Tensor& x, const at::Tensor& mem,
                  const at::Tensor&  attn_mask, const at::Tensor& key_padding_mask)
    {
        auto out = std::get<0>(multihead_attn->forward(x, mem, mem, key_padding_mask,false, attn_mask));
        return dropout2->forward(out);
    }

    // feed forward block
    at::Tensor _ff_block(const at::Tensor& x)
    {
        auto out = linear2->forward(dropout->forward(torch::relu(linear1->forward(x))));
        return dropout3->forward(out);
    }

    //Args:
    //            tgt: the sequence to the decoder layer (required).
    //            memory: the sequence from the last layer of the encoder (required).
    //            tgt_mask: the mask for the tgt sequence (optional).
    //            memory_mask: the mask for the memory sequence (optional).
    //            tgt_key_padding_mask: the mask for the tgt keys per batch (optional).
    //            memory_key_padding_mask: the mask for the memory keys per batch (optional).

    at::Tensor forward(
            const at::Tensor& tgt,
            const at::Tensor& mem,
            const at::Tensor& tgt_mask = {},
            const at::Tensor& mem_mask = {},
            const at::Tensor& tgt_key_padding_mask = {},
            const at::Tensor& mem_key_padding_mask = {})
    {
        auto x = tgt;
        x = x + _sa_block(norm1->forward(x), tgt_mask, tgt_key_padding_mask);
        x = x + _mha_block(norm2->forward(x), mem, mem_mask, mem_key_padding_mask);
        x = x + _ff_block(norm3->forward(x));

        return x;
    }

    //torch::nn::TransformerEncoderLayerOptions options;

    const int64_t d_model;

    /// self attention
    torch::nn::MultiheadAttention self_attn;

    /// multihead attention
    torch::nn::MultiheadAttention multihead_attn;

    /// feedforward first linear layer
    torch::nn::Linear linear1;

    /// feedforward dropout layer
    torch::nn::Dropout dropout;

    /// feedforward second linear layer
    torch::nn::Linear linear2;

    /// pre feedforward, normalization layer
    torch::nn::LayerNorm norm1;
    /// post feedfastward, normalization layer
    torch::nn::LayerNorm norm2;
    /// post feedfastward, normalization layer
    torch::nn::LayerNorm norm3;

    /// pre feedfastward, dropout layer
    torch::nn::Dropout dropout1;
    /// post feedfastward, dropout layer
    torch::nn::Dropout dropout2;
    /// post feedfastward, dropout layer
    torch::nn::Dropout dropout3;
};


std::shared_ptr<TSetNet> createTSetNet(std::string netmodel, QJsonObject& io_parms);
void saveTSetNet(std::string model_path, std::shared_ptr<TSetNet> snet, QJsonObject parms);
int loadTSetNet(std::string model_path, std::shared_ptr<TSetNet>& snet, QJsonObject& parms, bool create_newmodel = true);
void compute_affinity(std::shared_ptr<TSetNet> snet, std::vector<float>& x_input, cv::Mat& dys, cv::Mat& xembed, 
                    int max_data_length, std::string metric_learning_method, float& dysmax, bool update_dysmax,
                     bool return_xembed = false, float w_step = 0.6, float w_minoverlap=0.2);
void cluster_embedings(std::shared_ptr<TSetNet> snet, std::vector<float>& xin, std::vector<int>& mapx, 
                       std::vector<std::vector<size_t>>& clusters_accepted, std::vector<int>& i2c_map_final, bool hier_clustering, double rmax, bool allow_timeconflict,
                      std::string clustering_algo, int maxnumclusters, int max_data_length, 
                       std::string metric_learning_method, float dysmax, bool return_xembed, cv::Mat& dys0, cv::Mat& xembed0);

void cluster_embedings_enssemble(std::vector<std::shared_ptr<TSetNet>> snets, std::vector<float>& xin, std::vector<int>& mapx, 
                       std::vector<std::vector<size_t>>& clusters_accepted, std::vector<int>& i2c_map_final, bool hier_clustering, 
                       std::vector<double> rmaxs, bool allow_timeconflict,
                      std::string clustering_algo, int maxnumclusters, int max_data_length, 
                       std::string metric_learning_method, float dysmax_e, bool return_xembed, cv::Mat& dys0, cv::Mat& xembed0);


#endif // TSENET_H