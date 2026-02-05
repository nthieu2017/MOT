#include "ad_utils.h"
#include "motioncompensator.h"
#include "siamesesim.h"

extern std::string AppFeatureName;

bool has_appearance_data(TPosition p)
{
    return p.features().find(AppFeatureName) != p.features().end();
}

bool track_has_appearance_data(TTrack t)
{
    return t.target_features().find(AppFeatureName)!= t.target_features().end();
}

void track_motion_compensate(cv::Mat fr_motparams, unsigned char model_reset, cv::Mat& current_motparams, std::vector<TTrack>& tk_vec)
{
    if(!fr_motparams.empty())
    {
        if(model_reset)
        {
            //the reference frame is reset to the previous frame
            for(auto &tk : tk_vec)
            {
                tk.warp2d(fr_motparams.inv());
            }

        }
        else
        {
            if(!current_motparams.empty())
            {
                //get the transformation from the previous frame
                cv::Mat relTrans = TS::RelativeHomography(current_motparams, fr_motparams);


                //transform all target positions into the current frame
                for(auto &tk : tk_vec)
                {
                    tk.warp2d(relTrans);
                }
            }
        }

        fr_motparams.copyTo(current_motparams);
    }
}

bool is_Siamese(std::string featurename)
{
    return featurename.substr(0,7) == "Siamese";
}

int appDim()
{
    if(is_Siamese(appFeatureType()))
    {
        return SiameseDim();
    }
    else if(appFeatureType() == HISTVP1_STR)
    {
        return 30;
    }
    else if(appFeatureType() == AVINT_STR)
    {
        return 1;
    }
    else if(appFeatureType() == AVRGB_STR || appFeatureType() == AVrgb_STR || appFeatureType() == MedRGB_STR || appFeatureType() == Medrgb_STR)
    {
        return 3;
    }
    else
    {
        std::cout << "app features dim not available\n";
        exit(0);
    }
}