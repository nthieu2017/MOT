#ifndef TSFORMER_H
#define TSFORMER_H

#include <tsetnet.h>
#include <torch/nn/parallel/data_parallel.h>

void getframe_objidx(torch::Tensor x, const int indim, std::vector<torch::Tensor>& tmidxs, std::vector<torch::Tensor>& ftms, int& nidxmax, int queryselect=1);
void getembeds_byindx(torch::Tensor embeds, std::vector<torch::Tensor> tmidxs, int nidxmax, torch::Tensor& lfembeds, torch::Tensor& qmask);
std::vector<torch::Tensor> get_crossattention(torch::Tensor enc_out, torch::Tensor dec_out, std::vector<torch::Tensor> tmidxs);

struct CMultiheadAttentionImpl : public torch::nn::Module
{
    CMultiheadAttentionImpl(int _d_model, int _nhead) : d_model(_d_model), nhead(_nhead)
    {
        head_dim = _d_model / _nhead;
        
        fc_k = register_module("fc_k", torch::nn::Linear(_d_model, _d_model));
        fc_q = register_module("fc_q", torch::nn::Linear(_d_model, _d_model));
        fc_v = register_module("fc_v", torch::nn::Linear(_d_model, _d_model));
        fc_o = register_module("fc_o", torch::nn::Linear(_d_model, _d_model));
        
        scale = torch::sqrt(torch::ones({1})*head_dim).cuda();
        
    }
    virtual std::tuple<torch::Tensor, torch::Tensor> forward(const torch::Tensor& query, const torch::Tensor& key, const torch::Tensor& value,
            const torch::Tensor& query_padding_mask = {}, const torch::Tensor& key_padding_mask = {}, const torch::Tensor& addition_mask={})
    {
        //query : nq x nb x d_model
        //key:    nk x nb x kdim
        //value:  nk x nb x vdim
                
        int nq = query.size(0);
        int nb = query.size(1);
        int nk = key.size(0);
        
        auto Q = fc_q->forward(query.view({-1, d_model}));
        auto K = fc_k->forward(key.view({-1, d_model}));
        auto V = fc_v->forward(value.view({-1, d_model}));
        
        Q = Q.view({nq, nb, nhead, head_dim}).permute({1,2,0,3});   //nb x nhead x nq x head_dim
        K = K.view({nk, nb, nhead, head_dim}).permute({1,2,3,0});   //nb x nhead x head_dim x nk
        auto energy = torch::matmul(Q, K) / scale;                  //nb x nhead x nq x nk
        
        //std::cout << "energy:" << energy.sizes() << std::endl;
        
        torch::Tensor masks;
        if(key_padding_mask.numel()>0)
        {
            //std::cout << "key_padding_mask:" << key_padding_mask.sizes() << std::endl;
            masks = key_padding_mask.unsqueeze(1).unsqueeze(1).expand(energy.sizes());
            //std::cout << "masks:" << masks.sizes() << std::endl;
        }
        
        if(query_padding_mask.numel()>0)
        {
            //std::cout << "query_padding_mask:" << query_padding_mask.sizes() << std::endl;
            
            if(masks.numel()>0)
            {
                masks = masks.logical_or(query_padding_mask.unsqueeze(1).unsqueeze(-1).expand(energy.sizes()));
            }
            else
            {
                masks = query_padding_mask.unsqueeze(1).unsqueeze(-1).expand(energy.sizes());
            }
            
            //std::cout << "masks:" << masks.sizes() << std::endl;
        }
        
        if (masks.numel()>0)
        {
            energy = energy.masked_fill(masks, -1.e10);
        }
        
        //normalization along queries  (assign each key to a query)
        //energy = energy.softmax(2);
        
        //normalization along keys  (a new query is a weighted sum of assigned keys)
        auto attention = energy.softmax(3);                           //nb x nhead x nq x nk
        //std::cout << "attention:" << attention.sizes() << std::endl;
        
        auto x = torch::matmul(attention, V.view({nk, nb, nhead, head_dim}).permute({1,2,0,3}));          //nb x nhead  x nq  x head_dim
        //std::cout << "x:" << x.sizes() << std::endl;
        x = x.permute({2,0,1,3}).contiguous();                        //nq x nb x nhead x head_dim
        //std::cout << "x:" << x.sizes() << std::endl;
        
        x = fc_o->forward(x.view({-1, d_model}));
        x = x.view({nq, nb, d_model});
        
        //std::cout << "x:" << x.sizes() << std::endl;
        //exit(0);
        
        return std::tuple<torch::Tensor, torch::Tensor>(x, attention);
    }
            
    int d_model, nhead, head_dim;
    torch::nn::Linear fc_k{nullptr}, fc_q{nullptr}, fc_v{nullptr}, fc_o{nullptr};
    at::Tensor scale;
};

TORCH_MODULE(CMultiheadAttention);

struct CDecoderLayer : public torch::nn::Module
{
    CDecoderLayer(int _d_model, int _feed_forward_dim, int _nhead, float drpout):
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
                  const at::Tensor&  query_padding_mask, const at::Tensor& key_padding_mask)
    {
        auto out = std::get<0>(multihead_attn->forward(x, mem, mem, query_padding_mask, key_padding_mask));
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
        x = x + _mha_block(norm2->forward(x), mem, tgt_key_padding_mask, mem_key_padding_mask);
        x = x + _ff_block(norm3->forward(x));

        return x;
    }

    //torch::nn::TransformerEncoderLayerOptions options;

    const int64_t d_model;

    /// self attention
    torch::nn::MultiheadAttention self_attn;

    /// multihead attention
    CMultiheadAttention multihead_attn;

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

///////////////////////////////////////////////////////////////////////

struct TSFormer : public virtual torch::nn::Module
{
    virtual torch::Tensor encode(torch::Tensor x, torch::Tensor &x_mask) = 0;
    virtual torch::Tensor decode(torch::Tensor qury, torch::Tensor embeds, torch::Tensor qury_mask, torch::Tensor emb_mask ) = 0;
    virtual std::vector<torch::Tensor> querryscore_byindex(torch::Tensor x, torch::Tensor embeds, torch::Tensor emb_mask, std::vector<torch::Tensor> tmidxs, 
                            torch::Tensor& qmask, torch::Tensor& decs ) = 0;    
    virtual int input_dim() const=0;
    virtual int dim() const=0;    
    virtual std::shared_ptr<TSFormer> base() const
    {
        return std::shared_ptr<TSFormer>();
    }
    
    virtual bool hasbase() const
    {
        return false;
    }
    
    virtual void load_pretrained_app(std::string filename)
    {
    
    }
    
    virtual std::vector<torch::Tensor> forward_mask(torch::Tensor x, torch::Tensor &x_mask, 
        torch::Tensor &embeds, std::vector<torch::Tensor>& tmidxs, torch::Tensor& qmask, torch::Tensor& decs, int _queryselect=1)
    {
        //pass all objects through the encode to get their embeddings
        embeds = encode(x, x_mask);                                      //nmax x nb x d_model
        
        //get embeddings of the query objects (e.g. in the last frame if _queryselecte=1)
        int nb = x.size(0);
        int nidxmax;        
        tmidxs.clear();
        std::vector<torch::Tensor> ftms;        
        
        getframe_objidx(x, input_dim(), tmidxs, ftms, nidxmax, _queryselect);       //generate query object indexes        
        
        //decode using the indexed objects as query
        auto qscores_vec = querryscore_byindex(x, embeds, x_mask, tmidxs, qmask, decs );              
        
        return qscores_vec;
    }
    
    virtual std::vector<at::Tensor> queryloss(at::Tensor data, at::Tensor lab_full,  std::string& msg);
    virtual int num_extra_loss() const
    {
        return extra_loss_names().size();
    }
    virtual std::vector<std::string> extra_loss_names() const
    {
        return std::vector<std::string>();
    }
    virtual std::vector<at::Tensor> extra_loss(int u, at::Tensor data, at::Tensor embeds, at::Tensor lab_s, 
                                         at::Tensor pos_idx, at::Tensor q_idx)
    {
        return std::vector<at::Tensor>();
    }
    
    virtual std::string train_info() const
    {
        return std::string();
    }
    
    //query data using the objects in the last frame
    //returns: 
    //  qhardmax_vec:  ns x (nq+1) matrices containing the binary classification labels for each data sample and per each query object
    //  quidxs_vec: indexes of query objects within data
    //  realdata_idxs_vec: indexes of real data samples (so padded data with negative time stamps will be excluded)
    //  realqscores_vec: ns x (nq+1) matrices of query scores
    //  qlab_vec: also classification labels (index of the assigned query)
    std::vector<at::Tensor> lastframe_query(at::Tensor data, std::vector<at::Tensor>& quidxs_vec, std::vector<at::Tensor>& realdataidxs_vec,
                                                     std::vector<at::Tensor>& realqscores_vec, std::vector<at::Tensor>& qlab_vec);
                                                     
    std::vector<at::Tensor> lastframe_query_notimeconflict(at::Tensor data, 
                                                    std::vector<at::Tensor>& quidxs_vec, std::vector<at::Tensor>& realdataidxs_vec,
                                                     std::vector<at::Tensor>& realqscores_vec, std::vector<at::Tensor>& qlab_vec);
                                                     
    std::vector<at::Tensor> lastframe_query_multistage(at::Tensor data, 
                                                    std::vector<at::Tensor>& quidxs_vec, std::vector<at::Tensor>& realdataidxs_vec,
                                                     std::vector<at::Tensor>& realqscores_vec, std::vector<at::Tensor>& qlab_vec);
    
    int queryselect=1;
};

struct TSFormerA : public TSFormer
{
    TSFormerA(int _d=140, int _num_encode_layers=12, int _num_decode_layers=12, int _indim=3, int _f=512, int _nhead=4, float drpout=0.01, 
        int _queryselect=1) :
        d_model(_d),
        indim(_indim),
        fe(indim,d_model),        
        norm_final_enc(torch::nn::LayerNormOptions({d_model})),
        norm_final_dec(torch::nn::LayerNormOptions({d_model}))
    {
        queryselect = _queryselect;
        for(int i=0; i < _num_encode_layers; i++)
        {
            //enc->push_back(torch::nn::TransformerEncoderLayer(torch::nn::TransformerEncoderLayerOptions(d_model,_nhead).dim_feedforward(_f)));
            enc->push_back(UnifiedEncoderLayer(d_model, _f, _nhead, drpout, PRENORM));
        }

        for(int i=0; i < _num_decode_layers; i++)
        {
            dec->push_back(NormFirstDecoderLayer(d_model, _f, _nhead, drpout));
        }

        register_module("fe", fe);
        register_module("enc", enc);
        register_module("dec", dec);
        register_module("norm_final_enc", norm_final_enc);
        register_module("norm_final_dec", norm_final_dec);

        double init_value = 0.1;
        outlier_token = register_parameter("outlier_token",torch::ones(d_model)*init_value);
    }

    virtual torch::Tensor encode(torch::Tensor x, torch::Tensor &x_mask)
    {
        int nb = x.size(0);
        //std::cout << "x.size=" << x.sizes() << std::endl;
        auto input = x.view({nb, -1, indim});   //nb x nmax x indim
        int nmax = input.size(1);           //sequence length
        //std::cout << "input.size=" << input.sizes() << std::endl;
        //std::cout << input[1] << std::endl;

        auto x_data = input.permute({1, 0, 2});     //nmax x nb x indim
        //std::cout << "x_data size=" << x_data.sizes() << std::endl;
        x_data = x_data.reshape({-1,indim});
        //std::cout << x_data.view({nmax, nb, -1}).slice(1,0,1) << std::endl;arger size by setting the stride to 0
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

        enc_out = norm_final_enc->forward(enc_out);

        //std::cout << "enc_out size=" << enc_out.sizes() << std::endl;
        //std::cout << "enc_out=" << enc_out.slice(1,0,1) << std::endl;
        //exit(0);

        return enc_out;
    }
    
    virtual torch::Tensor decode(torch::Tensor qury, torch::Tensor embeds, torch::Tensor qury_mask, torch::Tensor emb_mask )
    {
        auto dec_out = qury;
        
        //std::cout << "querry size=" << dec_out.sizes() << std::endl;
        //std::cout << "qmask size=" << qmask.sizes() << std::endl;

        for(int i=0; i< dec->size(); i++)
        {
            dec_out = dec->ptr<NormFirstDecoderLayer>(i)->forward(dec_out, embeds, {}, {}, qury_mask, emb_mask );
        }

        dec_out = norm_final_dec->forward(dec_out);
        
        return dec_out;
    }
    
    virtual std::vector<torch::Tensor> querryscore_byindex(torch::Tensor x, torch::Tensor embeds, torch::Tensor emb_mask, std::vector<torch::Tensor> tmidxs, 
                            torch::Tensor& qmask, torch::Tensor& decs )
    {
        int nb = embeds.size(1);
        
        int nidxmax;        
        for(int u = 0; u < nb; u++)
        {            
            if(u==0 || nidxmax < tmidxs[u].numel())
            {
                nidxmax = tmidxs[u].numel();
            }
        }
        
        torch::Tensor lfembeds;
        getembeds_byindx(embeds, tmidxs, nidxmax, lfembeds, qmask);              //get embeddings for the indexed objects        
        
        //qmask: nidmax x nb
        //lfembeds: nidmax x nb x d_model

        //auto enc_out = embeds.permute({1, 0, 2});

        //add outlier to the padding mask
        auto outlier_mask = torch::zeros({nb,1}).to(torch::kBool).cuda();
        qmask = torch::cat({qmask, outlier_mask},1);

        //td::cout << "emb_mask size=" << emb_mask.sizes() << std::endl;
        //std::cout << "emb_mask=" << emb_mask[1].view({1, -1}) << std::endl;
        //std::cout << "embeds size=" << embeds.sizes() << std::endl;

        auto outlier_q = outlier_token.repeat({1,nb,1});
        //std::cout << "outlier_q size=" << outlier_q.sizes() << std::endl;
        
        //create queries for the decoder
        auto dec_out = torch::cat({lfembeds, outlier_q}, 0);                        
        dec_out = decode(dec_out, embeds, qmask, emb_mask );              //(nidmax+1) x nb x d_model

        //std::cout << "dec_out size=" << dec_out.sizes() << std::endl;
        
        decs = dec_out.permute({1, 0, 2});

        dec_out = dec_out.permute({1, 2, 0});                          // nb x d_model x (nidmax+1)

        //compute attention (dot-products between embdings and queries)
        auto enc_out = embeds.permute({1, 0, 2});                      // nb x nmax x d_model
        //std::cout << "dec_out size=" << dec_out.sizes() << std::endl;
        //std::cout << "enc_out size=" << enc_out.sizes() << std::endl;
        
        //verify norm
        //std::cout << "dec_out norm:" << dec_out.square().sum(2) << std::endl;
        //std::cout << "enc_out norm:" << enc_out.square().sum(2) << std::endl;        
                        
        std::vector<torch::Tensor> qscores_vec = get_crossattention(enc_out, dec_out, tmidxs);        
        
        return qscores_vec;
    }            

    virtual int input_dim() const
    {
        return indim;
    }
    
    virtual int dim() const
    {
        return d_model;
    }


    const int64_t d_model, indim;
    torch::nn::ModuleList enc, dec;
    torch::nn::Linear fe;
    torch::nn::LayerNorm norm_final_enc, norm_final_dec;   
    at::Tensor outlier_token;    
};

struct TSFormerB : public TSFormerA
{
    TSFormerB(int _d=140, int _num_encode_layers=12, int _num_decode_layers=12, int _indim=3, int _f=512, int _nhead=4, float drpout=0.01, 
        int _queryselect=-1) :
        TSFormerA(_d, _num_encode_layers, _num_decode_layers, _indim, _f, _nhead, drpout, _queryselect) 
        {
        
        }
};

struct TSFuser : public TSFormerA
{
    TSFuser(std::shared_ptr<TSFormer> _basenet, int _d=140, int _num_encode_layers=12, int _num_decode_layers=12, int _indim=3) :
        actual_indim(_indim),
        base_indim(_basenet->input_dim()),
        TSFormerA(_d, _num_encode_layers, _num_decode_layers, _indim - _basenet->input_dim() + _basenet->dim())
    {
        basenet = _basenet;
        basenet->eval();
    }
    
    virtual torch::Tensor encode(torch::Tensor x, torch::Tensor &x_mask)
    {
        //std::cout << "x:" << x.sizes() << std::endl;
        int nb = x.size(0);
        auto input = x.view({nb, -1, actual_indim});   //nb x nmax x indim
        int nmax = input.size(1);           //sequence length
        
        auto baseinput = input.slice(2, 0, base_indim);             //nb x nmax x base_indim
        //std::cout << "baseinput:" << baseinput.sizes() << std::endl;
        auto baseoutput = basenet->encode(baseinput, x_mask);      //nmax x nb x  basenet->dim()
        //std::cout << "baseoutput:" << baseoutput.sizes() << std::endl;
        //std::cout << "baseoutput:" << baseoutput.square().sum({2}) << std::endl;
        
        auto extrainput = input.slice(2, base_indim, actual_indim).permute({1, 0, 2});   //nmax x nb x (actual_indim - base_indim)                
        //merging
        auto x_data = torch::cat({baseoutput, extrainput}, 2);     //nmax x nb x (actual_indim - base_indim + basenet->dim()) = nmax x nb x indim
        //std::cout << "x_data size=" << x_data.sizes() << std::endl;
        x_data = x_data.reshape({-1,indim});
        //std::cout << x_data.view({nmax, nb, -1}).slice(1,0,1) << std::endl;
        x_data = fe->forward(x_data).view({nmax, nb, -1});      //nmax x nb x d_model
        
        auto enc_out = x_data;
        for(int i=0; i< enc->size(); i++)
        {
            enc_out = enc->ptr<UnifiedEncoderLayer>(i)->forward(enc_out, {}, x_mask);
        }

        enc_out = norm_final_enc->forward(enc_out);

        //std::cout << "enc_out:" << enc_out.sizes() << std::endl;
        return enc_out;
    }
                
    virtual std::vector<torch::Tensor> querryscore_byindex(torch::Tensor x, torch::Tensor embeds, torch::Tensor emb_mask, std::vector<torch::Tensor> tmidxs, 
                            torch::Tensor& qmask, torch::Tensor& decs )
    {                
        int nb = embeds.size(1);
        
        int nidxmax;        
        for(int u = 0; u < nb; u++)
        {            
            if(u==0 || nidxmax < tmidxs[u].numel())
            {
                nidxmax = tmidxs[u].numel();
            }
        }
        
        torch::Tensor lfembeds;
        getembeds_byindx(embeds, tmidxs, nidxmax, lfembeds, qmask);
        
        //qmask: nidmax x nb
        //lfembeds: nidmax x nb x d_model

        //auto enc_out = embeds.permute({1, 0, 2});

        //add outlier to the padding mask
        auto outlier_mask = torch::zeros({nb,1}).to(torch::kBool).cuda();
        qmask = torch::cat({qmask, outlier_mask},1);

        //std::cout << "x_mask size=" << emb_mask.sizes() << std::endl;
        //std::cout << "x_mask=" << emb_mask[1].view({1, -1}) << std::endl;
        //std::cout << "embeds size=" << embeds.sizes() << std::endl;

        auto outlier_q = outlier_token.repeat({1,nb,1});
        //std::cout << "outlier_q size=" << outlier_q.sizes() << std::endl;
        
        //create queries for the decoder
        auto dec_out = torch::cat({lfembeds, outlier_q}, 0);                        
        dec_out = decode(dec_out, embeds, qmask, emb_mask );              //(nidmax+1) x nb x d_model

        //std::cout << "dec_out size=" << dec_out.sizes() << std::endl;
        
        decs = dec_out.permute({1, 0, 2});

        dec_out = dec_out.permute({1, 2, 0});                          // nb x d_model x (nidmax+1)

        //compute attention (dot-products between embdings and queries)
        auto enc_out = embeds.permute({1, 0, 2});                      // nb x nmax x d_model
        //std::cout << "dec_out size=" << dec_out.sizes() << std::endl;
        //std::cout << "enc_out size=" << enc_out.sizes() << std::endl;
        
        //verify norm
        //std::cout << "dec_out norm:" << dec_out.square().sum(2) << std::endl;
        //std::cout << "enc_out norm:" << enc_out.square().sum(2) << std::endl;       
                        
        std::vector<torch::Tensor> qscores_vec = get_crossattention(enc_out, dec_out, tmidxs);  
        //exit(0);
        
        return qscores_vec;
    }
        
    
    virtual int input_dim() const
    {
        return actual_indim;
    }
    
    virtual std::shared_ptr<TSFormer> base() const
    {
        return basenet;
    }
    
    virtual bool hasbase() const
    {
        return true;
    }
    
    std::shared_ptr<TSFormer> basenet;
    int actual_indim;
    int base_indim;
};

struct TSCluster : public TSFormerA
{
    TSCluster(int _d=140, int _num_encode_layers=12, int _num_decode_layers=12, int _indim=3, int _f=512, int _nhead=4, float drpout=0.01) :        
        TSFormerA(_d, _num_encode_layers, _num_decode_layers, _indim, _f, _nhead, drpout)
    {
        disthr = register_parameter("disthr",torch::zeros(1));
    }
    
    virtual std::vector<std::string> extra_loss_names() const
    {
        return {"cluster"};
    }
    virtual std::vector<at::Tensor> extra_loss(int u, at::Tensor data, at::Tensor embeds, at::Tensor lab_s, 
                                         at::Tensor pos_idx, at::Tensor q_idx);
    at::Tensor disthr;
};

struct TSFormerC : public TSFormer
{
    TSFormerC(int _d=140, int _num_encode_layers=12, int _interpol_dim = 256, int _indim=3, int _f=512, int _nhead=4, float drpout=0.01, 
        int _queryselect = -1) :
        d_model(_d),
        indim(_indim),
        fe(indim,d_model),    
        interpol_dim(_interpol_dim),
        interpol1(d_model+1, _interpol_dim),
        interpol2(_interpol_dim, 2),
        norm_final_enc(torch::nn::LayerNormOptions({d_model}))
    {
        queryselect = _queryselect;
        for(int i=0; i < _num_encode_layers; i++)
        {
            //enc->push_back(torch::nn::TransformerEncoderLayer(torch::nn::TransformerEncoderLayerOptions(d_model,_nhead).dim_feedforward(_f)));
            enc->push_back(UnifiedEncoderLayer(d_model, _f, _nhead, drpout, PRENORM));
        }        

        register_module("fe", fe);
        register_module("enc", enc);        
        register_module("norm_final_enc", norm_final_enc);     
        register_module("interpol1", interpol1);
        register_module("interpol2", interpol2);
        disthr = register_parameter("disthr", 15.*torch::ones(1).to(torch::kFloat));
        
    }
    
    virtual torch::Tensor encode(torch::Tensor x, torch::Tensor &x_mask)
    {
        int nb = x.size(0);
        //std::cout << "x.size=" << x.sizes() << std::endl;
        auto input = x.view({nb, -1, indim});   //nb x nmax x indim
        int nmax = input.size(1);           //sequence length
        //std::cout << "input.size=" << input.sizes() << std::endl;
        //std::cout << input[1] << std::endl;

        auto x_data = input.permute({1, 0, 2});     //nmax x nb x indim
        //std::cout << "x_data size=" << x_data.sizes() << std::endl;
        x_data = x_data.reshape({-1,indim});
        //std::cout << x_data.view({nmax, nb, -1}).slice(1,0,1) << std::endl;arger size by setting the stride to 0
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

        enc_out = norm_final_enc->forward(enc_out);

        //std::cout << "enc_out size=" << enc_out.sizes() << std::endl;
        //std::cout << "enc_out=" << enc_out.slice(1,0,1) << std::endl;
        //exit(0);

        return enc_out;
    }
    
    virtual std::vector<torch::Tensor> querryscore_byindex(torch::Tensor x, torch::Tensor embeds, torch::Tensor emb_mask, 
                    std::vector<torch::Tensor> tmidxs, torch::Tensor& qmask, torch::Tensor& decs )
    {
        int nb = x.size(0);
        //std::cout << "embeds size=" << embeds.sizes() << std::endl;    //nmax x nb x d_model
        auto input = x.view({nb, -1, indim});                          //nb x nmax x indim
        //std::cout << "input.size=" << input.sizes() << std::endl;
        auto tm_data = input.slice(2,0,1).permute({1, 0, 2});          //nmax x nb x 1
        //std::cout << "tm_data.size=" << tm_data.sizes() << std::endl;
        
        auto xys = input.slice(2,1,3).permute({1, 0, 2});          //nmax x nb x 2
             
        std::vector<torch::Tensor> qscores_vec;
        int nmax = tm_data.size(0);
        for(int u = 0; u < nb; u++)
        {            
            auto emb_s = embeds.slice(1,u, u+1);                       //nmax x 1 x d_model
            //std::cout << "emb_s:" << emb_s.sizes() << std::endl;
            
            auto tm_s = tm_data.slice(1,u, u+1);
            auto lftm = tm_s.index(tmidxs[u]);
            //std::cout << "lftm:" << lftm.sizes() << std::endl;
            int nq = lftm.size(0);
            
            auto emb_ext = emb_s.expand({nmax, nq, d_model});
            //std::cout << "emb_ext:" << emb_ext.sizes() << std::endl;
            
            lftm = lftm.squeeze(1);
            lftm = lftm.unsqueeze(0);                          //1 x nq x 1
            //std::cout << "lftm:" << lftm.sizes() << std::endl;
            auto lftm_ext = lftm.expand({nmax, nq, 1});
            //std::cout << "lftm_ext:" << lftm_ext.sizes() << std::endl;
            
            auto dec = decode(lftm_ext, emb_ext, {}, {} );
            //std::cout << "dec:" << dec.sizes() << std::endl;
            
            auto xys_s = 100*xys.slice(1,u, u+1);
            //std::cout << "xys_s:" << xys_s.sizes() << std::endl;
            
            auto err = - torch::norm(dec - xys_s.expand(dec.sizes()),2,{2});
            //std::cout << "err:" << err.sizes() << std::endl;
            
            auto th_ext = - disthr.expand({nmax, 1});
            //std::cout << "th_ext:" << th_ext.sizes() << std::endl;
            
            auto qscore = torch::cat({err, th_ext}, 1);
            //std::cout << "qscore:" << qscore.sizes() << std::endl;
            
            qscores_vec.push_back(qscore);        
        }
        
        return qscores_vec;
        
    }       
    
    virtual torch::Tensor decode(torch::Tensor tm_data, torch::Tensor embeds, torch::Tensor qury_mask, torch::Tensor emb_mask )
    {
        //combine embeddings and time
        auto interpol_data = torch::cat({tm_data, embeds}, 2);
        //std::cout << "interpol_data.size=" << interpol_data.sizes() << std::endl;
        interpol_data = interpol_data.view({-1, d_model + 1});
        
        interpol_data = interpol1->forward(interpol_data);
        interpol_data = interpol2->forward(interpol_data);   
        
        interpol_data = interpol_data.view({tm_data.size(0), tm_data.size(1), 2} );
        
        return interpol_data;
    }
    
    virtual int input_dim() const
    {
        return indim;
    }
    
    virtual int dim() const
    {
        return d_model;
    }        
        
    virtual std::vector<std::string> extra_loss_names() const
    {
        return {"rec"};
    }
    
    virtual std::string train_info() const
    {
        std::stringstream ss;
        ss << " thr=" << std::setw(8) << std::setprecision(4) << disthr.item<float>() << " ";
        return ss.str();
    }
    virtual std::vector<at::Tensor> extra_loss(int u, at::Tensor data, at::Tensor embeds, at::Tensor lab_s, 
                                         at::Tensor pos_idx, at::Tensor q_idx);
    
    const int64_t d_model, indim, interpol_dim;
    torch::nn::ModuleList enc;
    torch::nn::Linear fe, interpol1, interpol2;
    torch::nn::LayerNorm norm_final_enc;   
    at::Tensor disthr;
};

#include "mresnet.h"

struct TSQuerier : public TSFormerA
{
    TSQuerier(int _d=140, int _num_encode_layers=12, int _num_decode_layers=12, int _motiondim=3, int _smdim = 128) :
        actual_indim(_motiondim + 224*224*3),
        TSFormerA(_d, _num_encode_layers, _num_decode_layers, _motiondim + _smdim)
    {        
        smnet = register_module("smnet", MsmResNet50(_smdim));            
    }
    
    virtual torch::Tensor encode(torch::Tensor x, torch::Tensor &x_mask)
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
        
        auto im_data = input.slice(2, 3, actual_indim);   //nb x nmax x 150528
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
        
        auto im_ft = torch::zeros({nb * nmax, smnet->embedded_dim()}).to(torch::kFloat).cuda();
        //std::cout << "im_fr grad=" << im_ft.requires_grad() << std::endl;
        im_ft = im_ft.index_put(pos_idx, im_ft_sub);
        //std::cout << "im_ft size=" << im_ft.sizes() << std::endl;
        //std::cout << "im_fr grad=" << im_ft.requires_grad() << std::endl;
        im_ft = im_ft.view({nb,nmax,-1});
        //std::cout << "im_ft size=" << im_ft.sizes() << std::endl;
                        
        auto mot_data = input.slice(2, 0,3);           //nb x nmax x 3
        //std::cout << "mot_data size=" << mot_data.sizes() << std::endl;
        
        auto x_data = torch::cat({mot_data, im_ft}, 2);     //nb x nxmax x indim (128 +3)
        x_data = x_data.permute({1, 0, 2});     //nmax x nb x actual_indim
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

        enc_out = norm_final_enc->forward(enc_out);

        //std::cout << "enc_out size=" << enc_out.sizes() << std::endl;
        //std::cout << "enc_out=" << enc_out.slice(1,0,1) << std::endl;
        //exit(0);

        return enc_out;
    }
    
    virtual int input_dim() const
    {
        return actual_indim;
    }
    
    virtual int dim() const
    {
        return d_model;
    }
    
    virtual void load_pretrained_app(std::string filename)
    {        
        smnet->load_pretrained(filename);                
    }
    
    int actual_indim;
    MsmResNet50 smnet;
};

struct MotAppQuerier : public TSFormerA
{
    // useapp = 1  : use real-time Siamese net features
    //        = 0  : all appearance features are set to zero
    //        = 2  : use precomputed appearance features
    //        = 3  : use randomly generated appearance features
    
    //usemot  = 1  : supply the provided time,x,y to the motion encoder to generate embeddings
    //        = 0  : replace the motion embeddings by zeros
    //        = 2  : replace the motion embeddings by random number
    MotAppQuerier(int _useapp = 1, int _usemot = 1, bool _frozenmot=false, int _d=240, 
                int _num_encode_layers=6, int _num_decode_layers=6, int _num_motionencode_layers=6,
                int _motionindim=3, int _motionembedim = 100, int _smdim = 128, int _fmot=512, int _nhead=4, float drpout=0.01) :
        useapp(_useapp), usemot(_usemot), frozenmot(_frozenmot), motionindim(_motionindim), motionembedim(_motionembedim),
        motfc(_motionindim,_motionembedim), smdim(_smdim),
        norm_mot_enc(torch::nn::LayerNormOptions({_motionembedim})),        
        TSFormerA(_d, _num_encode_layers, _num_decode_layers, _motionembedim + _smdim)
    {        
        smnet = register_module("smnet", MsmResNet50(_smdim)); 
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
            motenc->push_back(UnifiedEncoderLayer(_motionembedim, _fmot, _nhead, drpout, PRENORM));
        }
        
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
    
    virtual torch::Tensor encode(torch::Tensor x, torch::Tensor &x_mask)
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

        enc_out = norm_final_enc->forward(enc_out);

        //std::cout << "enc_out size=" << enc_out.sizes() << std::endl;
        //std::cout << "enc_out=" << enc_out.slice(1,0,1) << std::endl;
        //exit(0);

        return enc_out;
    }
        
    int useapp, usemot;
    bool frozenmot;
    int actual_indim;
    
    MsmResNet50 smnet;   
    
    torch::nn::ModuleList motenc;
    torch::nn::Linear motfc;
    torch::nn::LayerNorm norm_mot_enc;
    
    int num_motionencode_layers;
    int motionindim;
    int motionembedim;
    
    int smdim;
    
    virtual int input_dim() const
    {
        return actual_indim;
    }
    
    virtual void load_pretrained_app(std::string filename)
    {        
        smnet->load_pretrained(filename);                
    }
};

struct TSClusterB : public MotAppQuerier
{
    TSClusterB(int _useapp = 1, int _usemot = 1, bool _frozenmot=false, int _d=240, 
                int _num_encode_layers=6, int _num_decode_layers=6, int _num_motionencode_layers=6,
                int _motionindim=3, int _motionembedim = 100, int _smdim = 128, int _fmot=512, int _nhead=4, float drpout=0.01) :        
        MotAppQuerier(_useapp, _usemot, _frozenmot, _d, _num_encode_layers, _num_decode_layers, _num_motionencode_layers,
                _motionindim, _motionembedim, _smdim, _fmot, _nhead, drpout)
    {
        disthr = register_parameter("disthr",torch::zeros(1));
    }
    
    virtual std::vector<std::string> extra_loss_names() const
    {
        return {"cluster"};
    }
    virtual std::vector<at::Tensor> extra_loss(int u, at::Tensor data, at::Tensor embeds, at::Tensor lab_s, 
                                         at::Tensor pos_idx, at::Tensor q_idx);
    at::Tensor disthr;
};

void traintsformer(QJsonObject root);
void validatetsformer(QJsonObject root, int seed);

int loadTSFormer(std::string model_path, std::shared_ptr<TSFormer>& snet, QJsonObject& parms, bool create_newmodel = true);

#endif TSFORMER_H

    