#include "tsetnet.h"
#include "json_utils.h"
#include <QJsonArray>
#include <QJsonDocument>
#include "ad_utils.h"


void saveTSetNet(std::string model_path, std::shared_ptr<TSetNet> snet, QJsonObject parms)
{
    torch::serialize::OutputArchive sarchive, out_archive;
    snet->save(sarchive);
    out_archive.write("model", sarchive);

    QJsonDocument jsonDoc(parms);
    QString jsonString = jsonDoc.toJson(QJsonDocument::Indented);
    out_archive.write("params", jsonString.toStdString());

    out_archive.save_to(model_path);
}

int loadTSetNet(std::string model_path, std::shared_ptr<TSetNet>& snet, QJsonObject& parms, bool create_newmodel)
{
    std::cout << "loading " << model_path << std::endl;
    torch::serialize::InputArchive in_archive, sarchive;
    in_archive.load_from(model_path);

    in_archive.read("model", sarchive);

    torch::IValue pval;
    in_archive.read("params", pval);
    std::string paramstr = pval.toStringRef();

    QJsonDocument d = QJsonDocument::fromJson(QString::fromStdString(paramstr).toUtf8());
    parms = d.object();

    std::string netmodel =  parms["netmodel"].toString().toStdString();
    if(netmodel.length()>0)
    {
        if(create_newmodel)
        {
            snet = createTSetNet(netmodel, parms);
        }
        snet->load(sarchive);
        return 0;
    }
    else
    {
        std::cout << "netmodel missing\n";
        return 1;
    }
}

std::shared_ptr<TSetNet> createTSetNet2(QJsonObject& io_parms)
{
    std::string tsnet = "PreNorm";
    get_parameter_json(io_parms, "tsnet", tsnet);
    int dim = 140;
    get_parameter_json(io_parms, "dim", dim);
    int nlayers = 12;
    get_parameter_json(io_parms, "nlayers", nlayers);
    float simulated_motion = 1;
    get_parameter_json(io_parms, "simulated_motion", simulated_motion);
    int use_appearance = 0;
    get_parameter_json(io_parms, "use_appearance", use_appearance);     
    bool use_size = false;
    get_parameter_json(io_parms, "use_size", use_size);
    std::string basenetfile = "backup/PreNorm_140_12CS/best_model.pt";
    get_parameter_json(io_parms, "basenetfile", basenetfile);
    std::string modelsuffix;
    get_parameter_json(io_parms, "modelsuffix", modelsuffix);
    
    std::string mixstr = simulated_motion < 1 ? "Mix" : "";
    
    if(use_appearance)
    {
        std::stringstream ss;
        if(!basenetfile.empty())
        {
            //Fusers
            std::shared_ptr<TSetNet> basenet;
            QJsonObject parms;        
            loadTSetNet(basenetfile, basenet, parms);
            basenet->eval();
            std::shared_ptr<TSetNet> snet = std::shared_ptr<TSetNet>(new PreNormFuser(basenet, dim, nlayers, 3 + appDim()));  //132 = 129 + 3            
            ss << "Fuser" + mixstr + appFeatureType() + "_" << dim << "_" << nlayers << "_" <<  modelsuffix;
            io_parms["netmodel"] = QString::fromStdString(ss.str());
            return snet;
        }
    }
    else 
    {
        std::stringstream ss;
        ss << tsnet + "_" << dim << "_" << nlayers << "_" <<  modelsuffix;
        io_parms["netmodel"] = QString::fromStdString(ss.str());
        
        if(tsnet=="PreNorm")
        {
            std::shared_ptr<TSetNet> snet = std::shared_ptr<TSetNet>(new UnifiedEncoder(PRENORM, dim, nlayers));
            return snet;
        }
        else if(tsnet=="PostNorm")
        {
            std::shared_ptr<TSetNet> snet = std::shared_ptr<TSetNet>(new UnifiedEncoder(POSTNORM, dim, nlayers));
            return snet;
        }
        else if(tsnet=="LayerScale")
        {
            std::shared_ptr<TSetNet> snet = std::shared_ptr<TSetNet>(new UnifiedEncoder(LAYERSCALE, dim, nlayers));
            return snet;
        }
    }
    
    std::cout << "Failed to create a TSNet model\n";
    exit(0);        
}

std::shared_ptr<TSetNet> createTSetNet(std::string netmodel, QJsonObject& io_parms)
{            
    int use_motion = 1;
    int use_appearance = 0;
    bool use_size = false;
    std::string basenetfile;
    std::string appfeature;
        
    get_parameter_json(io_parms, "basenetfile", basenetfile);
    std::string basenetfile_default  = "backup/PreNorm_140_18MIXCamt01w4/best_model.pt";
    
    std::shared_ptr<TSetNet> snet;
    
    //motion only
    if(netmodel== "PreNorm_140_12")
    {
        snet = std::shared_ptr<TSetNet>(new UnifiedEncoder(PRENORM, 140, 12));        
    }
    else if(netmodel== "PreNorm_140_18")
    {
        snet = std::shared_ptr<TSetNet>(new UnifiedEncoder(PRENORM, 140, 18));        
    }
    else if(netmodel== "PreNorm_240_12")
    {
        snet = std::shared_ptr<TSetNet>(new UnifiedEncoder(PRENORM, 240, 12));
    }
    else if(netmodel== "PostNorm_240_12")
    {
        snet = std::shared_ptr<TSetNet>(new UnifiedEncoder(POSTNORM, 240, 12));        
    }
    else if(netmodel== "PreNorm_140_24")
    {
        snet = std::shared_ptr<TSetNet>(new UnifiedEncoder(PRENORM, 140, 24));        
    }
    else if(netmodel== "PreNorm_240_24")
    {
        snet = std::shared_ptr<TSetNet>(new UnifiedEncoder(PRENORM, 240, 12));        
    }
    else if(netmodel== "PreNorm_140_36")
    {
        snet = std::shared_ptr<TSetNet>(new UnifiedEncoder(PRENORM, 140, 36));        
    }
    else if(netmodel== "PreNorm_140_48")
    {
        snet = std::shared_ptr<TSetNet>(new UnifiedEncoder(PRENORM, 140, 48));        
    }
    else if(netmodel== "LayerScale_140_12")
    {
        snet = std::shared_ptr<TSetNet>(new UnifiedEncoder(LAYERSCALE, 140, 12));        
    }
    else if(netmodel== "LayerScale_240_12")
    {
        snet = std::shared_ptr<TSetNet>(new UnifiedEncoder(LAYERSCALE, 240, 12));        
    }
    else if(netmodel== "LayerScale_140_18")
    {
        snet = std::shared_ptr<TSetNet>(new UnifiedEncoder(LAYERSCALE, 140, 18));        
    }
    else if(netmodel== "LayerScale_140_24")
    {
        snet = std::shared_ptr<TSetNet>(new UnifiedEncoder(LAYERSCALE, 140, 24));        
    }
    else if(netmodel== "LayerScale_140_30")
    {
        snet = std::shared_ptr<TSetNet>(new UnifiedEncoder(LAYERSCALE, 140, 30));        
    }
    else if(netmodel== "LayerScale_140_36")
    {
        snet = std::shared_ptr<TSetNet>(new UnifiedEncoder(LAYERSCALE, 140, 36));        
    }
    //joint motion + appearance
    else if(netmodel== "PreNormVP1_240_12")
    {
        snet = std::shared_ptr<TSetNet>(new UnifiedEncoder(PRENORM, 240, 12, 33));        
    }        
    else if(netmodel== "SRGB8_240_12")
    {
        snet = std::shared_ptr<TSetNet>(new UnifiedEncoder(PRENORM, 240, 12, 6));        
    }
    else if(netmodel== "PreNormAVRGB_240_12")
    {
        snet = std::shared_ptr<TSetNet>(new UnifiedEncoder(PRENORM, 240, 12, 6));        
    }    
    else if(netmodel== "FuserMixAVrgb_240_12" || netmodel== "FuserAVrgb_240_12")
    {
        use_appearance = 1;        
        appfeature = AVrgb_STR;
        
        std::shared_ptr<TSetNet> basenet;
        QJsonObject parms;
        if(basenetfile.empty()) basenetfile = "backup/LayerScale_140_24Mix2CSt01w4/best_model.pt";
        loadTSetNet(basenetfile, basenet, parms);
        basenet->eval();
        snet = std::shared_ptr<TSetNet>(new PreNormFuser(basenet, 240, 12, 6));        
    }
    else if(netmodel== "FuserAVrgbSz_240_12")
    {
        use_appearance = 1;        
        appfeature = AVrgb_STR;
        use_size = true;
        
        std::shared_ptr<TSetNet> basenet;
        QJsonObject parms;
        if(basenetfile.empty()) basenetfile = "backup/LayerScale_140_24Mix2CSt01w4/best_model.pt";
        else
        {
            std::cout << "used the provided basenet:" << basenetfile << std::endl;
        }
        loadTSetNet(basenetfile, basenet, parms);
        basenet->eval();
        snet = std::shared_ptr<TSetNet>(new PreNormFuser(basenet, 240, 12, 9));      //9 = 6 + 3(w,h,aspr)  
    }
    else if(netmodel== "FuserMixVP1_240_12" || netmodel== "FuserVP1_240_12")
    {
        use_appearance = 1;        
        appfeature = HISTVP1_STR;
        
        std::shared_ptr<TSetNet> basenet;
        QJsonObject parms;
        if(basenetfile.empty()) basenetfile = basenetfile_default;
        loadTSetNet(basenetfile, basenet, parms);
        basenet->eval();
        snet = std::shared_ptr<TSetNet>(new PreNormFuser(basenet, 240, 12, 33));        
    }    
    else if(netmodel== "FuserAvInt_240_12")
    {
        use_appearance = 1;        
        appfeature = AVINT_STR;
        
        std::shared_ptr<TSetNet> basenet;
        QJsonObject parms;
        if(basenetfile.empty()) basenetfile = basenetfile_default;
        loadTSetNet(basenetfile, basenet, parms);
        basenet->eval();
        snet = std::shared_ptr<TSetNet>(new PreNormFuser(basenet, 240, 12, 4));        
    }    
    else if(netmodel== "FuserMixMOTRes50u_dis_240_12")
    {
        use_appearance = 1;        
        appfeature = "SiameseMOTRes50u_dis";
        
        std::shared_ptr<TSetNet> basenet;
        QJsonObject parms;        
        if(basenetfile.empty()) basenetfile = basenetfile_default;
        else
        {
            std::cout << "used the provided basenet:" << basenetfile << std::endl;
        }
        loadTSetNet(basenetfile, basenet, parms);
        basenet->eval();
        snet = std::shared_ptr<TSetNet>(new PreNormFuser(basenet, 240, 12, 132));  //132 = 129 + 3        
    }
    else if(netmodel== "FuserMOTRes50u_dis_240_12B")
    {
        use_appearance = 1;        
        appfeature = "SiameseMOTRes50u_dis";
        
        std::shared_ptr<TSetNet> basenet;
        QJsonObject parms;        
        if(basenetfile.empty()) basenetfile = "backup/LayerScale_140_24Mix2CSt01w4/best_model.pt";
        else
        {
            std::cout << "used the provided basenet:" << basenetfile << std::endl;
        }
        loadTSetNet(basenetfile, basenet, parms);
        basenet->eval();
        snet = std::shared_ptr<TSetNet>(new PreNormFuser(basenet, 240, 12, 132));  //132 = 129 + 3        
    }
    else if(netmodel== "MOTRes50u_dis_240_12")
    {
        use_appearance = 1;        
        appfeature = "SiameseMOTRes50u_dis";
        use_motion = 0;
        
        snet = std::shared_ptr<TSetNet>(new UnifiedEncoder(PRENORM, 240, 12, 130)); //129 + 1        
    }
    else if(netmodel== "MixRes50_dis_240_12")
    {
        use_appearance = 1;        
        appfeature = "SiameseMixRes50_dis";
        use_motion = 0;
        
        snet = std::shared_ptr<TSetNet>(new UnifiedEncoder(PRENORM, 240, 12, 129)); //128 + 1        
    }
    else if(netmodel== "FuserMixRes50_dis_240_12")
    {                
        use_appearance = 1;        
        appfeature = "SiameseMixRes50_dis";
        
        std::shared_ptr<TSetNet> basenet;
        QJsonObject parms;        
        if(basenetfile.empty()) basenetfile = basenetfile_default;
        else
        {
            std::cout << "used the provided basenet:" << basenetfile << std::endl;
        }
        loadTSetNet(basenetfile, basenet, parms);
        basenet->eval();
        snet = std::shared_ptr<TSetNet>(new PreNormFuser(basenet, 240, 12, 131));  //131 = 128 + 3  
    }
    else if(netmodel== "smResNet50_256_proxy_260_12")
    {
        use_appearance = 1;        
        appfeature = "SiamesesmResNet50_256_proxy";
        use_motion = 0;
        
        snet = std::shared_ptr<TSetNet>(new UnifiedEncoder(PRENORM, 260, 12, 257)); //256 + 1        
    }
    else if(netmodel== "smResNet50_256_proxy_320_12")
    {
        use_appearance = 1;        
        appfeature = "SiamesesmResNet50_256_proxy";
        use_motion = 0;
        
        snet = std::shared_ptr<TSetNet>(new UnifiedEncoder(PRENORM, 320, 12, 257)); //256 + 1        
    }
    else if(netmodel== "FusersmResNet50_256_proxy_260_12")
    {
        use_appearance = 1;        
        appfeature = "SiamesesmResNet50_256_proxy";
        
        std::shared_ptr<TSetNet> basenet;
        QJsonObject parms;        
        if(basenetfile.empty()) basenetfile = basenetfile_default;
        loadTSetNet(basenetfile, basenet, parms);
        basenet->eval();
        snet = std::shared_ptr<TSetNet>(new PreNormFuser(basenet, 260, 12, 259));  //259 = 256 + 3        
    }
    else if(netmodel== "FuserMixmbMixRes50_dis_240_12")
    {
        use_appearance = 1;        
        appfeature = "SiamesembMixRes50_dis";
        
        std::shared_ptr<TSetNet> basenet;
        QJsonObject parms;        
        if(basenetfile.empty()) basenetfile = basenetfile_default;
        else
        {
            std::cout << "used the provided basenet:" << basenetfile << std::endl;
        }
        loadTSetNet(basenetfile, basenet, parms);
        basenet->eval();
        snet = std::shared_ptr<TSetNet>(new PreNormFuser(basenet, 240, 12, 131));  //132 = 128 + 3        
    }
    else if(netmodel== "FuserMixmbResNet50V2_dis_240_12")
    {
        use_appearance = 1;        
        appfeature = "SiamesembResNet50V2_dis";
        
        std::shared_ptr<TSetNet> basenet;
        QJsonObject parms;     
        if(basenetfile.empty()) basenetfile = basenetfile_default;
        else
        {
            std::cout << "used the provided basenet:" << basenetfile << std::endl;
        }
        loadTSetNet(basenetfile, basenet, parms);
        basenet->eval();
        snet = std::shared_ptr<TSetNet>(new PreNormFuser(basenet, 240, 12, 131));  //132 = 128 + 3        
    }
    else if(netmodel== "mbMixRes50_dis_240_12")
    {
        use_appearance = 1;        
        appfeature = "SiamesembMixRes50_dis";
        use_motion = 0;
        
        snet = std::shared_ptr<TSetNet>(new UnifiedEncoder(PRENORM, 240, 12, 129)); //128 + 1        
    }
    else if(netmodel== "mbResNet50V2_dis_240_12")
    {
        use_appearance = 1;        
        appfeature = "SiamesembResNet50V2_dis";
        use_motion = 0;
        
        snet = std::shared_ptr<TSetNet>(new UnifiedEncoder(PRENORM, 240, 12, 129)); //128 + 1                
    }    
    else if(netmodel== "AppMot_240_66")
    {
        QJsonObject modelspecifics = io_parms["model_specifics"].toObject();
        int AppMotuseapp = 0;
        get_parameter_json(modelspecifics, "AppMot_useapp", AppMotuseapp, true);
        int AppMotusemot = 1;
        get_parameter_json(modelspecifics, "AppMot_usemot", AppMotusemot, true);
        bool AppMotfrozenmot = false;
        get_parameter_json(modelspecifics, "AppMot_frozenmot", AppMotfrozenmot, true);
        if(AppMotuseapp == 1)
        {
            //compute Siamese net features in real-time,
            use_appearance = 1; 
            appfeature = Online_RAW224x224_STR;
        }
        else if(AppMotuseapp == 2)
        {
            //use precomputed appearance features
            use_appearance = 1; 
            appfeature ="SiameseMixRes50_dis";
        }
        snet = std::shared_ptr<TSetNet>(new TAppMot(AppMotuseapp, AppMotusemot, AppMotfrozenmot, 240, 6, 6 ));                         
    }
    else if(netmodel== "AddOnRes50_dis_140_12" || netmodel== "AddOnRes50_dis_140_18")
    {                
        use_appearance = 1;        
        appfeature = "SiameseMixRes50_dis";
        
        std::shared_ptr<TSetNet> basenet;
        QJsonObject parms;        
        if(basenetfile.empty()) basenetfile = basenetfile_default;
        else
        {
            std::cout << "used the provided basenet:" << basenetfile << std::endl;
        }
        loadTSetNet(basenetfile, basenet, parms);
        basenet->eval();
        
        int num_encode_layers = netmodel== "AddOnRes50_dis_140_18" ? 18 : 12;
        snet = std::shared_ptr<TSetNet>(new PreNormAddOn(basenet, num_encode_layers, 128));  //128 is add-on dim
    }    
    else
    {
        std::cout << "unrecognized net model\n";
        exit(0);
    }
    
    io_parms["use_motion"] = use_motion;
    io_parms["use_appearance"] = use_appearance;
    io_parms["use_size"] = use_size;
    io_parms["basenetfile"] = QString::fromStdString(basenetfile);
    io_parms["appfeature"] = QString::fromStdString(appfeature);
    
    return snet;
}


tsJitScript::tsJitScript(std::string filepath, int _d_model, int _indim, float _thr) : 
        d_model(_d_model), indim(_indim)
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
            
    disthr = torch::ones(1).cuda()*_thr;
    
    net.to(torch::kCUDA);
}

torch::Tensor tsJitScript::forward_mask(torch::Tensor x, torch::Tensor &x_mask) 
{    
    std::vector<torch::jit::IValue> input;
    input.push_back(x);
    //std::cout << x.device() <<" " << x.sizes() << "\n";
    //auto out = net.forward(input).toTensor();    
    auto output = net.forward(input).toTuple();
    auto out = output->elements()[0].toTensor(); // 1st output;
    x_mask = output->elements()[1].toTensor(); // 2nd output;
    //std::cout << "net call completed " <<out.sizes() << " " << out.device() << "\n";
    //std::cout << "x_mask: " <<x_mask.sizes() << std::endl;
    
    return out; 
}