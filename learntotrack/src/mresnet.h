#ifndef MRESNET_H
#define MRESNET_H

#include <torch/torch.h>
#include "torchvision/models/general.h"

namespace mvision {
namespace models {
template <typename Block>
struct ResNetImpl;

namespace _resnetimpl {
// 3x3 convolution with padding
torch::nn::Conv2d conv3x3(
    int64_t in,
    int64_t out,
    int64_t stride = 1,
    int64_t groups = 1);

// 1x1 convolution
torch::nn::Conv2d conv1x1(int64_t in, int64_t out, int64_t stride = 1);

struct VISION_API BasicBlock : virtual torch::nn::Module, torch::nn::Cloneable<BasicBlock> {
  template <typename Block>
  friend struct mvision::models::ResNetImpl;

  int64_t stride, inplanes, planes;
  torch::nn::Sequential downsample{nullptr};
  std::vector<int64_t> dsprms;

  torch::nn::Conv2d conv1{nullptr}, conv2{nullptr};
  torch::nn::BatchNorm2d bn1{nullptr}, bn2{nullptr};

  static int expansion;

  BasicBlock(
      int64_t inplanes,
      int64_t planes,
      int64_t stride = 1,
      std::vector<int64_t> _dsprms = std::vector<int64_t>(),
      int64_t groups = 1,
      int64_t base_width = 64);

  torch::Tensor forward(torch::Tensor x);
    
  virtual void reset() override;
};

struct VISION_API Bottleneck : virtual torch::nn::Module,  torch::nn::Cloneable<Bottleneck> {
  template <typename Block>
  friend struct mvision::models::ResNetImpl;

  int64_t stride, inplanes, planes, width, groups;
  torch::nn::Sequential downsample{nullptr};
  std::vector<int64_t> dsprms;

  torch::nn::Conv2d conv1{nullptr}, conv2{nullptr}, conv3{nullptr};
  torch::nn::BatchNorm2d bn1{nullptr}, bn2{nullptr}, bn3{nullptr};

  static int expansion;

  Bottleneck(
      int64_t inplanes,
      int64_t planes,
      int64_t stride = 1,
      std::vector<int64_t> _dsprms = std::vector<int64_t>(),
      int64_t groups = 1,
      int64_t base_width = 64);

  torch::Tensor forward(torch::Tensor X);
    
  virtual void reset() override;
};
} // namespace _resnetimpl

template <typename Block>
struct ResNetImpl : public virtual torch::nn::Module, public torch::nn::Cloneable<ResNetImpl<Block>> {
  int64_t groups, base_width, inplanes, num_classes;
  std::vector<int> layers;
  bool zero_init_residual;
  
  torch::nn::Conv2d conv1{nullptr};
  torch::nn::BatchNorm2d bn1{nullptr};
  torch::nn::Sequential layer1{nullptr}, layer2{nullptr}, layer3{nullptr}, layer4{nullptr};
  torch::nn::Linear fc{nullptr};

  torch::nn::Sequential _make_layer(
      int64_t planes,
      int64_t blocks,
      int64_t stride = 1);

  ResNetImpl(
      const std::vector<int>& _layers,
      int64_t _num_classes = 1000,
      bool _zero_init_residual = false,
      int64_t groups = 1,
      int64_t width_per_group = 64) : groups(groups),
      base_width(width_per_group),
      inplanes(64), num_classes(_num_classes), layers(_layers), zero_init_residual(_zero_init_residual)
      {
         reset();
      }

  torch::Tensor forward(torch::Tensor X);
  
  virtual void reset() override
  {
      conv1 = register_module("conv1",  torch::nn::Conv2d(torch::nn::Conv2dOptions(3, 64, 7).stride(2).padding(3).bias(false)));      
      bn1 = register_module("bn1", torch::nn::BatchNorm2d(64));
      
      layer1 = register_module("layer1", _make_layer(64, layers[0])) ;
      layer2 = register_module("layer2", _make_layer(128, layers[1], 2));
      layer3 = register_module("layer3", _make_layer(256, layers[2], 2));
      layer4 = register_module("layer4", _make_layer(512, layers[3], 2));
      
      fc = register_module("fc", torch::nn::Linear(512 * Block::expansion, num_classes));
      
      for (auto& module : modules(/*include_self=*/false)) {
        if (auto M = dynamic_cast<torch::nn::Conv2dImpl*>(module.get()))
          torch::nn::init::kaiming_normal_(
              M->weight,
              /*a=*/0,
              torch::kFanOut,
              torch::kReLU);
        else if (auto M = dynamic_cast<torch::nn::BatchNorm2dImpl*>(module.get())) {
          torch::nn::init::constant_(M->weight, 1);
          torch::nn::init::constant_(M->bias, 0);
        }
      }

      // Zero-initialize the last BN in each residual branch, so that the residual
      // branch starts with zeros, and each residual block behaves like an
      // identity. This improves the model by 0.2~0.3% according to
      // https://arxiv.org/abs/1706.02677
      if (zero_init_residual)
        for (auto& module : modules(/*include_self=*/false)) {
          if (auto* M = dynamic_cast<_resnetimpl::Bottleneck*>(module.get()))
            torch::nn::init::constant_(M->bn3->weight, 0);
          else if (auto* M = dynamic_cast<_resnetimpl::BasicBlock*>(module.get()))
            torch::nn::init::constant_(M->bn2->weight, 0);
        }
  }
};

template <typename Block>
torch::nn::Sequential ResNetImpl<Block>::_make_layer(
    int64_t planes,
    int64_t blocks,
    int64_t stride) {
  //torch::nn::Sequential downsample = nullptr;
  std::vector<int64_t> dsprms;
  if (stride != 1 || inplanes != planes * Block::expansion) {
      dsprms.resize(4);
      dsprms[0] = inplanes;
      dsprms[1] = planes * Block::expansion;
      dsprms[2] = stride;
      dsprms[3] = planes * Block::expansion;
      
      //downsample = torch::nn::Sequential(
      //  _resnetimpl::conv1x1(inplanes, planes * Block::expansion, stride),
      //  torch::nn::BatchNorm2d(planes * Block::expansion));
  }

  torch::nn::Sequential layers;
  layers->push_back(
      Block(inplanes, planes, stride, dsprms, groups, base_width));

  inplanes = planes * Block::expansion;

  for (int i = 1; i < blocks; ++i)
    layers->push_back(Block(inplanes, planes, 1, std::vector<int64_t>(), groups, base_width));

  return layers;
}


template <typename Block>
torch::Tensor ResNetImpl<Block>::forward(torch::Tensor x) {
  x = conv1->forward(x);
  x = bn1->forward(x).relu_();
  x = torch::max_pool2d(x, 3, 2, 1);

  x = layer1->forward(x);
  x = layer2->forward(x);
  x = layer3->forward(x);
  x = layer4->forward(x);

  x = torch::adaptive_avg_pool2d(x, {1, 1});
  x = x.reshape({x.size(0), -1});
  x = fc->forward(x);

  return x;
}

struct VISION_API ResNet18Impl : ResNetImpl<_resnetimpl::BasicBlock> {
  ResNet18Impl(int64_t num_classes = 1000, bool zero_init_residual = false);
};

struct VISION_API ResNet34Impl : ResNetImpl<_resnetimpl::BasicBlock> {
  ResNet34Impl(int64_t num_classes = 1000, bool zero_init_residual = false);
};

struct VISION_API ResNet50Impl : ResNetImpl<_resnetimpl::Bottleneck> {
  ResNet50Impl(int64_t num_classes = 1000, bool zero_init_residual = false);
};

struct VISION_API ResNet101Impl : ResNetImpl<_resnetimpl::Bottleneck> {
  ResNet101Impl(int64_t num_classes = 1000, bool zero_init_residual = false);
};

struct VISION_API ResNet152Impl : ResNetImpl<_resnetimpl::Bottleneck> {
  ResNet152Impl(int64_t num_classes = 1000, bool zero_init_residual = false);
};

struct VISION_API ResNext50_32x4dImpl : ResNetImpl<_resnetimpl::Bottleneck> {
  ResNext50_32x4dImpl(
      int64_t num_classes = 1000,
      bool zero_init_residual = false);
};

struct VISION_API ResNext101_32x8dImpl : ResNetImpl<_resnetimpl::Bottleneck> {
  ResNext101_32x8dImpl(
      int64_t num_classes = 1000,
      bool zero_init_residual = false);
};

struct VISION_API WideResNet50_2Impl : ResNetImpl<_resnetimpl::Bottleneck> {
  WideResNet50_2Impl(
      int64_t num_classes = 1000,
      bool zero_init_residual = false);
};

struct VISION_API WideResNet101_2Impl : ResNetImpl<_resnetimpl::Bottleneck> {
  WideResNet101_2Impl(
      int64_t num_classes = 1000,
      bool zero_init_residual = false);
};

template <typename Block>
struct VISION_API ResNet : torch::nn::ModuleHolder<ResNetImpl<Block>> {
  using torch::nn::ModuleHolder<ResNetImpl<Block>>::ModuleHolder;
};

TORCH_MODULE(ResNet18);
TORCH_MODULE(ResNet34);
TORCH_MODULE(ResNet50);
TORCH_MODULE(ResNet101);
TORCH_MODULE(ResNet152);
TORCH_MODULE(ResNext50_32x4d);
TORCH_MODULE(ResNext101_32x8d);
TORCH_MODULE(WideResNet50_2);
TORCH_MODULE(WideResNet101_2);

} // namespace models
} // namespace vision

void torchvision_normalize(at::Tensor& img_tensor);
struct MsmResNet50Impl : public virtual torch::nn::Module, public torch::nn::Cloneable<MsmResNet50Impl>
{
    MsmResNet50Impl(int _dim=128) : dim(_dim)
    {
        reset();
    }
    
    virtual torch::Tensor forward(torch::Tensor img_tensor)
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
    
    virtual int embedded_dim()
    {
        return dim;
    }
    
    void load_pretrained(std::string filename)
    {        
        try
        {
            std::string pretrainfile = filename.empty() ? "resnet50.pt" :filename;        
            torch::load(basenet, pretrainfile);  
            std::cout << "pre-trained resenet " << pretrainfile << " loaded\n"; 
        }
        catch(...)
        {
            std::cout << "failed loading a resnet50 model, trying loading a full siamese net\n";
            torch::serialize::InputArchive in_archive, sarchive;
            in_archive.load_from(filename);            
            in_archive.read("model", sarchive);            
            load(sarchive);
            std::cout << "pre-trained siamese net " << filename << " loaded\n"; 
        }
    }
    
    torch::nn::Linear linear1{nullptr};
    mvision::models::ResNet50 basenet{nullptr};
    int dim;
    
    virtual void reset() override
    {
        linear1 = register_module("linear1", torch::nn::Linear(2048, dim));
        basenet = register_module("basenet1", mvision::models::ResNet50());
    }
};

TORCH_MODULE(MsmResNet50);

#endif // RESNET_H
