#include "siamese_model.h"
#include <torch/script.h>
#include "torchvision/ROIAlign.h"

void torchvision_normalize(at::Tensor &img_tensor)
{
    img_tensor = img_tensor/255.0;
    auto r = img_tensor.slice(1,0,1).sub(0.485).div(0.229);
    auto g = img_tensor.slice(1,1,2).sub(0.456).div(0.224);
    auto b = img_tensor.slice(1,2,3).sub(0.406).div(0.225);
    img_tensor =  torch::cat({r,g,b},1);
}

//////////////////////////////////////////////////

smResNet50::smResNet50(int _dim) : dim(_dim), linear1(2048, _dim)
{
    register_module("linear1", linear1);
    register_module("basenet1", basenet);
}

void smResNet50::load_pretrained(std::string filename)
{
    if(use_pretrained)
    {
        std::string pretrainfile = filename.empty() ? "resnet50.pt" :filename;        
        torch::load(basenet, pretrainfile);  
        std::cout << "pre-trained " << pretrainfile << " loaded\n";                
    }
}

torch::Tensor smResNet50::forward_one(torch::Tensor img_tensor)
{
    torchvision_normalize(img_tensor);

    //classification
    //auto x = basenet->forward(img_tensor);

    auto x = basenet->conv1->forward(img_tensor);
    x = basenet->bn1->forward(x).relu_();
    x = torch::max_pool2d(x, 3, 2, 1);

    x = basenet->layer1->forward(x);
    x = basenet->layer2->forward(x);
    x = basenet->layer3->forward(x);
    x = basenet->layer4->forward(x);

    x = torch::adaptive_avg_pool2d(x, {1, 1});

    x = x.view({x.size(0),-1});

    x = linear1->forward(x);

    //normalization
    x =  x / x.norm(2,1).view({x.sizes()[0], -1});

    return x;
}

torch::Tensor smResNet50::embedded_sim(torch::Tensor emb1, torch::Tensor emb2)
{
    auto diff = torch::abs(emb1 - emb2);

    auto sim = diff.norm(2,1).view({diff.size(0),-1});

    sim = 1 - sim;

    return sim;
}

//////////////////////////////////////


smResNet50u::smResNet50u(bool _uncertain) : uncertainty_mode(_uncertain), linear2(2048,1)
{
    register_module("linear2", linear2);

    if(uncertainty_mode)
    {
        //in the uncertainty mode, the basenet and linear1 are freezed. Only linear2 is updated.
        //Typically, the model is trained in the regular mode first and then switched to the uncertainty mode for training linear2
        for(auto& p: linear1->parameters())
        {
            p.requires_grad_(false);
        }
        for(auto& p: basenet->parameters())
        {
            p.requires_grad_(false);
        }
    }
    else
    {
        //in the regular mode, linear2 is not changed
        //this mode trains the basenet and linear1
        for(auto& p: linear2->parameters())
        {
            p.requires_grad_(false);
        }
    }
}

void smResNet50u::load_pretrained(std::string filename)
{
    smResNet50::load_pretrained(filename);

    if(uncertainty_mode)
    {
        for(auto& p: basenet->parameters())
        {
            p.requires_grad_(false);
        }
    }
}

torch::Tensor smResNet50u::forward_one(torch::Tensor img_tensor)
{
    torchvision_normalize(img_tensor);

    //classification
    //auto x = basenet->forward(img_tensor);

    auto x = basenet->conv1->forward(img_tensor);
    x = basenet->bn1->forward(x).relu_();
    x = torch::max_pool2d(x, 3, 2, 1);

    x = basenet->layer1->forward(x);
    x = basenet->layer2->forward(x);
    x = basenet->layer3->forward(x);
    x = basenet->layer4->forward(x);

    x = torch::adaptive_avg_pool2d(x, {1, 1});

    x = x.view({x.size(0),-1});

    //embeded vector
    auto v = linear1->forward(x);

    //normalization
    v =  v / v.norm(2,1).view({v.sizes()[0], -1});

    //return v;

    //uncertainty
    auto s = 0.25 + 0.75*torch::sigmoid(linear2->forward(x));

    return torch::cat({v,s},1);
}

torch::Tensor smResNet50u::embedded_sim(torch::Tensor emb1, torch::Tensor emb2)
{
    auto v1 = emb1.slice(1,0, 128);
    auto s1 = emb1.slice(1,128, 129 );

    auto v2 = emb2.slice(1,0, 128);
    auto s2 = emb2.slice(1,128, 129 );

    auto diff = torch::abs(v1 - v2);

    auto sim = diff.norm(2,1).view({diff.size(0),-1});

    //std::cout << (s1 + s2) << std::endl;

    if(uncertainty_mode)
    {
        sim = torch::div(sim, s1 + s2);
    }

    //std::cout <<sim << std::endl;

    return 1 - sim;
}

float smResNet50u::uncertainty(torch::Tensor emb)
{
    auto s = emb.slice(1,128,129);
    return s.item<float>();
}

///////////////////////////////////////////////////////////////////////////////////////

mbResNet50::mbResNet50(int _dim) : dim(_dim), linear1(1024, _dim)
{
    register_module("linear1", linear1);
    register_module("basenet1", basenet);
}

void mbResNet50::load_pretrained(std::string filename)
{
    if(use_pretrained)
    {
        std::string pretrainfile = filename.empty() ? "resnet50.pt" :filename;        
        torch::load(basenet, pretrainfile);  
        std::cout << "pre-trained " << pretrainfile << " loaded\n";                
    }
}

torch::Tensor mbResNet50::forward_one(torch::Tensor imgbox)
{
    //std::cout << imgbox.sizes() << std::endl;
    int nb = imgbox.size(0);
    
    //extract image data
    auto img_tensor = imgbox.slice(1, 0, 3*in_width()*in_height()).view({-1, 3, in_height(), in_width()});
    //std::cout << "img_tensor=" << img_tensor.sizes() << std::endl;
    
    //the rest is box data
    auto box_tensor = imgbox.slice(1, 3*in_width()*in_height(), imgbox.size(1));
    box_tensor = box_tensor.view({nb, -1, 4});
    //std::cout << "box_tensor=" << box_tensor.sizes() << std::endl;
    int boxes_per_im = box_tensor.size(1);
    
    //add batch index to box data
    auto batchidx = torch::range(0, nb-1, 1).cuda();
    //std::cout << "batchidx=" << batchidx << std::endl;
    batchidx = batchidx.view({nb,1}).repeat({1, boxes_per_im}).unsqueeze(-1);
    //std::cout << "batchidx=" << batchidx.sizes() << std::endl;
    
    box_tensor = torch::cat({batchidx, box_tensor}, 2);
    //std::cout << "box_tensor=" << box_tensor.sizes() << std::endl;
    auto xmin = box_tensor.slice(2, 1,2).view(-1);
    auto non_neg = (xmin >= 0).to(torch::kFloat);
    //std::cout << "xmin=" << xmin.sizes() << std::endl;
    box_tensor = box_tensor.view({-1, 5});
    auto pos_idx = torch::nonzero_numpy(non_neg)[0];
    box_tensor = box_tensor.index(pos_idx);
    //std::cout << "box_tensor=" << box_tensor.sizes() << std::endl;
    
    torchvision_normalize(img_tensor);

    //classification
    //auto x = basenet->forward(img_tensor);

    auto x = basenet->conv1->forward(img_tensor);
    x = basenet->bn1->forward(x).relu_();
    x = torch::max_pool2d(x, 3, 2, 1);

    x = basenet->layer1->forward(x);
    x = basenet->layer2->forward(x);
    x = basenet->layer3->forward(x);
    //std::cout << "x3=" << x.sizes() << std::endl;
    
    const double spatial_scale = 14.0/(double) 224.0;
    int pooled_height = 1;
    int pooled_width = 1;
    
    //std::cout << "box=" << box_tensor.slice(0,10,20) << std::endl;
    
    auto roif = roi_align(x, box_tensor, spatial_scale, pooled_height, pooled_width, -1, false);
    //std::cout << "roif=" << roif.sizes() << std::endl;
    
    //x = basenet->layer4->forward(x); 
    //std::cout << "x4=" << x.sizes() << std::endl;

    //x = torch::adaptive_avg_pool2d(x, {1, 1});
    
    //x = x.view({x.size(0),-1});
    
    x = roif.view({roif.size(0),-1});

    x = linear1->forward(x);

    //normalization
    x =  x / x.norm(2,1).view({x.sizes()[0], -1});

    return x;
}

torch::Tensor mbResNet50::embedded_sim(torch::Tensor emb1, torch::Tensor emb2)
{
    auto diff = torch::abs(emb1 - emb2);

    auto sim = diff.norm(2,1).view({diff.size(0),-1});

    sim = 1 - sim;

    return sim;
}

///////////////////////////////////////////////////////////////////////////////////////

mbResNet50V2::mbResNet50V2(int _dim) : dim(_dim), linear1(2048, _dim)
{
    int imsize;
    basenet = PIM::make_ResNetV2("resnetv2_50x1_bitm", imsize);
    register_module("linear1", linear1);
    register_module("basenet1", basenet);
}

void mbResNet50V2::load_pretrained(std::string filename)
{
    if(use_pretrained)
    {
        std::string pretrainfile = filename.empty() ? "resnetv2_50x1_bitm.pt" :filename;        
        torch::load(basenet, pretrainfile);  
        std::cout << "pre-trained " << pretrainfile << " loaded\n";                
    }
}

torch::Tensor mbResNet50V2::forward_one(torch::Tensor imgbox)
{
    //std::cout << imgbox.sizes() << std::endl;
    int nb = imgbox.size(0);
    
    //extract image data
    auto img_tensor = imgbox.slice(1, 0, 3*in_width()*in_height()).view({-1, 3, in_height(), in_width()});
    //std::cout << "img_tensor=" << img_tensor.sizes() << std::endl;
    
    //the rest is box data
    auto box_tensor = imgbox.slice(1, 3*in_width()*in_height(), imgbox.size(1));
    box_tensor = box_tensor.view({nb, -1, 4});
    //std::cout << "box_tensor=" << box_tensor.sizes() << std::endl;
    int boxes_per_im = box_tensor.size(1);
    
    //add batch index to box data
    auto batchidx = torch::range(0, nb-1, 1).cuda();
    //std::cout << "batchidx=" << batchidx << std::endl;
    batchidx = batchidx.view({nb,1}).repeat({1, boxes_per_im}).unsqueeze(-1);
    //std::cout << "batchidx=" << batchidx.sizes() << std::endl;
    
    box_tensor = torch::cat({batchidx, box_tensor}, 2);
    //std::cout << "box_tensor=" << box_tensor.sizes() << std::endl;
    auto xmin = box_tensor.slice(2, 1,2).view(-1);
    auto non_neg = (xmin >= 0).to(torch::kFloat);
    //std::cout << "xmin=" << xmin.sizes() << std::endl;
    box_tensor = box_tensor.view({-1, 5});
    auto pos_idx = torch::nonzero_numpy(non_neg)[0];
    box_tensor = box_tensor.index(pos_idx);
    //std::cout << "box_tensor=" << box_tensor.sizes() << std::endl;
    
    torchvision_normalize(img_tensor);

    //classification
    //auto x = basenet->forward(img_tensor);   
    
    auto x = basenet->forward_features(img_tensor);
    //std::cout << "x=" << x.sizes() << std::endl;    
    
    const double spatial_scale = 14.0/(double) 448.0;
    int pooled_height = 1;
    int pooled_width = 1;
    
    //std::cout << "box=" << box_tensor.slice(0,10,20) << std::endl;
    
    auto roif = roi_align(x, box_tensor, spatial_scale, pooled_height, pooled_width, -1, false);
    //std::cout << "roif=" << roif.sizes() << std::endl;
    
    //x = basenet->layer4->forward(x); 
    //std::cout << "x4=" << x.sizes() << std::endl;

    //x = torch::adaptive_avg_pool2d(x, {1, 1});
    
    //x = x.view({x.size(0),-1});
    
    x = roif.view({roif.size(0),-1});    
    //std::cout << "x=" << x.sizes() << std::endl;    

    x = linear1->forward(x);

    //normalization
    x =  x / x.norm(2,1).view({x.sizes()[0], -1});

    return x;
}

torch::Tensor mbResNet50V2::embedded_sim(torch::Tensor emb1, torch::Tensor emb2)
{
    auto diff = torch::abs(emb1 - emb2);

    auto sim = diff.norm(2,1).view({diff.size(0),-1});

    sim = 1 - sim;

    return sim;
}

///////////////////////////////////////////////////////////////////////////////////////

smJitScript::smJitScript(std::string filepath, int _dim, int _width, int _height) : dim(_dim), width(_width), height(_height)
{
    try {
        // Deserialize the ScriptModule from a file using torch::jit::load().
        net = torch::jit::load(filepath);
        std::cout << "torch script " << filepath << " loaded\n";
    }
    catch (const c10::Error& e) {
        std::cerr << "error loading the model " << filepath << "\n";
        exit(0);
    }
    
    net.to(torch::kCUDA);
}

torch::Tensor smJitScript::forward_one(torch::Tensor img_tensor)
{
    torchvision_normalize(img_tensor);
        
    std::vector<torch::jit::IValue> input;
    input.push_back(img_tensor);
    auto out = net.forward(input).toTensor();        
    
    return out; 
}

torch::Tensor smJitScript::embedded_sim(torch::Tensor emb1, torch::Tensor emb2)
{
    auto diff = torch::abs(emb1 - emb2);

    auto sim = diff.norm(2,1).view({diff.size(0),-1});

    sim = 1 - sim;

    return sim;
}
