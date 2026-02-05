#include <torch/torch.h>
#include <QCoreApplication>
#include <QFile>
#include <QJsonDocument>
#include <QJsonObject>
#include <QJsonArray>
#include <iostream>
#include "validate_tsetnet.h"
#include "tnext.h"
#include "tsformer.h"
#include "json_utils.h"
#include "siamesesim.h"
#include "confnet.h"

#include <random>

std::default_random_engine generator;

void set_seed(int m)
{
    generator.seed(m);
}

std::string AppFeatureName = NOAPP_STR;
std::string appFeatureType() { return  AppFeatureName;}

int nBins = 50;
int VP2nbin() { return nBins;}

std::string featureStoreDir = "features/";
int force_compute_newfeatues = 0;
extern bool compute_featues_onfly;
extern bool compute_motparams_onfly;

static float _minvisibility = 0.6;
float minvisibility() { return _minvisibility;}

void set_appfeature(QJsonObject parms)
{
    get_parameter_json(parms, "appfeature", AppFeatureName, true);
    if(is_Siamese(AppFeatureName))
    {
        SetSiameseModel(AppFeatureName);
    }
}

int main(int argc, char *argv[])
{
    QCoreApplication a(argc, argv);

    if(argc < 2){
        fprintf(stderr, "usage: %s json_parameter_file\n", argv[0]);
        return 0;
    }
    
    QJsonObject root;
    
    if(load_json(argv[1], root) <0)
    {
        return -1;
    }
    
    std::string workmode = root["workmode"].toString().toStdString();
    
    int seed = 2222222;
    get_parameter_json(root, "seed", seed, true);
    
    get_parameter_json(root, "featureDir", featureStoreDir);
    get_parameter_json(root, "force_compute_newfeatues", force_compute_newfeatues);
    get_parameter_json(root, "compute_featues_onfly", compute_featues_onfly);
    get_parameter_json(root, "minvisibility", _minvisibility);        
            
    if (workmode == "traintrackset")
    {        
        traintracksetnet(root);        
    }
    else if (workmode == "validatetrackset")
    {        
        validatetracksetnet(root, seed);        
    }
    else if (workmode == "validatetrackset_ensemble")
    {
        validatetracksetnet_ensemble(root, seed);
    }
    else if (workmode == "traintracknext")
    {        
        traintsetnext(root);
    }
    else if (workmode == "validatetracknext")
    {                
        validatesetnext(root, seed);
    }
    else if (workmode == "traintsformer")
    {        
        traintsformer(root);
    }
    else if (workmode == "validatetsformer")
    {        
        validatetsformer(root, seed);
    }
    else if (workmode == "trainconfnet")
    {        
        trainconfnet(root);
    }
}