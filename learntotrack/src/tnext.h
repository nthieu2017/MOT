#ifndef TSETNEXT_H
#define TSETNEXT_H

#include "tsetnet.h"

struct TSetNext : public virtual torch::nn::Module
{
    TSetNext(int _d=140, int _num_encode_layers=12, int _num_decode_layers=12, int _indim=3, int _f=512, int _nhead=4, float drpout=0.01) :
        d_model(_d),
        indim(_indim),
        fe(indim,d_model),
        norm_final_enc(torch::nn::LayerNormOptions({d_model})),
        norm_final_dec(torch::nn::LayerNormOptions({d_model}))
    {
        for(int i=0; i < _num_encode_layers; i++)
        {
            //enc->push_back(torch::nn::TransformerEncoderLayer(torch::nn::TransformerEncoderLayerOptions(d_model,_nhead).dim_feedforward(_f)));
            enc->push_back(UnifiedEncoderLayer(d_model, _f, _nhead, drpout, PRENORM));
        }

        for(int i=0; i < _num_decode_layers; i++)
        {
            dec->push_back(UnifiedEncoderLayer(d_model, _f, _nhead, drpout, PRENORM));
        }

        register_module("fe", fe);
        register_module("enc", enc);
        register_module("dec", dec);
        register_module("norm_final_enc", norm_final_enc);
        register_module("norm_final_dec", norm_final_dec);

        double init_value = 0.1;
        end_token = register_parameter("end_token",torch::ones(d_model)*init_value);
    }

    virtual torch::Tensor encode(torch::Tensor x, torch::Tensor &x_mask)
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

        enc_out = norm_final_enc->forward(enc_out);

        //std::cout << "enc_out size=" << enc_out.sizes() << std::endl;
        //std::cout << "enc_out=" << enc_out.slice(1,0,1) << std::endl;
        //exit(0);

        return enc_out;
    }

    virtual torch::Tensor forward_mask(torch::Tensor x, torch::Tensor &x_mask)
    {
        auto embeds = encode(x, x_mask);
        //std::cout << "embeds size=" << embeds.sizes() << std::endl;

        //auto enc_out = embeds.permute({1, 0, 2});
        int nb = x.size(0);

        auto et_mask = torch::zeros({nb,1}).to(torch::kBool).cuda();

        //std::cout << "x_mask size=" << x_mask.sizes() << std::endl;
        //std::cout << "x_mask=" << x_mask[1].view({1, -1}) << std::endl;

        auto et_data = end_token.repeat({1,nb,1});
        //std::cout << "et_data size=" << et_data.sizes() << std::endl;
        auto dec_out = torch::cat({embeds, et_data}, 0);

        for(int i=0; i< dec->size(); i++)
        {
            dec_out = dec->ptr<UnifiedEncoderLayer>(i)->forward(dec_out, {}, torch::cat({x_mask, et_mask},1));
        }

        dec_out = norm_final_dec->forward(dec_out);

        //std::cout << "dec_out size=" << dec_out.sizes() << std::endl;

        dec_out = dec_out.permute({1, 2, 0});

        auto enc_out = embeds.permute({1, 0, 2});
        //std::cout << "dec_out size=" << dec_out.sizes() << std::endl;
        //std::cout << "enc_out size=" << enc_out.sizes() << std::endl;
        //exit(0);

        //auto self_dis = 2*torch::sigmoid(torch::cdist(dec_out, enc_out)) - 1;
        auto out = torch::matmul(enc_out, dec_out);
        //std::cout << "out size=" << out.sizes() << std::endl;
        //exit(0);

        return out;
    }

    virtual int input_dim() const
    {
        return indim;
    }


    const int64_t d_model, indim;
    torch::nn::ModuleList enc, dec;
    torch::nn::Linear fe;
    torch::nn::LayerNorm norm_final_enc, norm_final_dec;
    at::Tensor end_token;
};

void traintsetnext(QJsonObject root);
void validatesetnext(QJsonObject root, int seed);

#endif //TSETNEXT_H