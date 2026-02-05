#include "ad_utils.h"
#include <QDir>
#include <QFuture>
#include <QtConcurrent/QtConcurrent>
#include "motioncompensator.h"
#include <fstream>
#include "json_utils.h"

bool parseJsonPosition(QJsonObject node, std::map<std::string, int>& name2class, TPosition& p)
{
    if(!node["visible"].isNull())
    {
        double vis = node["visible"].toDouble();
        p.visibility() = vis;

        if(vis < minvisibility())
        {
            return false;
        }
    }
    else
    {
        p.visibility() = 1;
    }

    std::string lab = node["class"].toString().toStdString();
    if(name2class.find(lab)==name2class.end())
    {
        int m = name2class.size();
        name2class[lab] = m;
    }
    p.class_lab() = name2class[lab];

    QJsonObject box = node["bndBox"].toObject();
    p.xmin() = box["xmin"].toDouble();
    p.ymin() = box["ymin"].toDouble();
    p.xmax() = box["xmax"].toDouble();
    p.ymax() = box["ymax"].toDouble();
    if(!node["trackID"].isNull())  p.trackID()  = node["trackID"].toInt();

    return true;
}

int parseJson_gt(std::string jsonfile, std::string imagefolder, std::vector<TPosition>& tps, std::string& image_path)
{
    QString val;
    QFile file;
    file.setFileName(QString::fromStdString(jsonfile));
    file.open(QIODevice::ReadOnly | QIODevice::Text);
    if(!file.isOpen())
    {
        std::cout << "could not open " << jsonfile << std::endl;
        return -1;
    }
    val = file.readAll();
    file.close();

    QJsonDocument d = QJsonDocument::fromJson(val.toUtf8());
    QJsonObject root = d.object();

    QJsonValue sequence_name = root["sequenceName"];
    QJsonValue image_name = root["imageName"];

    std::map<std::string, int> name2class;

    if(!image_name.isNull() )
    {
        image_path = imagefolder + "/" + image_name.toString().toStdString();

        QJsonValue objval = root["object"];
        if(!objval.isNull())
        {
            if(objval.isArray())
            {
                QJsonArray detects = objval.toArray();

                for(int i=0; i< detects.size(); i++)
                {
                    TPosition pp;
                    if(parseJsonPosition(detects[i].toObject(), name2class, pp))
                    {
                        //std::cout << d.xmin() << " " << d.ymin() << " " << d.xmax() << " " << d.ymax() << " " << d.class_lab() << std::endl;

                        pp.imfile() = image_path;
                        tps.push_back(pp);
                    }
                }
            }
            else
            {
                TPosition pp;
                if(parseJsonPosition(objval.toObject(), name2class, pp))
                {
                    //std::cout << d.xmin() << " " << d.ymin() << " " << d.xmax() << " " << d.ymax() << " " << d.class_lab() << std::endl;

                    pp.imfile() = image_path;
                    tps.push_back(pp);
                }
            }
        }
    }
}

bool loadobjectfromjsonfile(QString ftjsonfile,QJsonObject& jsobj)
{
    QString val;
    QFile file;
    file.setFileName(ftjsonfile);
    file.open(QIODevice::ReadOnly | QIODevice::Text);
    if(file.isOpen())
    {
        val = file.readAll();
        file.close();

        QJsonDocument d = QJsonDocument::fromJson(val.toUtf8());
        jsobj = d.object();
        return true;
    }

    return false;
}

bool writeobjecttojsonfile(QString ftjsonfile,QJsonObject jsobj)
{
    QJsonDocument jsonDoc(jsobj);
    QString jsonString = jsonDoc.toJson(QJsonDocument::Indented);

    std::ofstream fsn(ftjsonfile.toStdString(), std::ofstream::out);

    if(fsn.is_open())
    {
        fsn << jsonString.toStdString();
        fsn.close();
    }
}

bool is_online_features(std::string appfeature)
{
    return appfeature == Online_RAW224x224_STR;
}

extern std::string featureStoreDir;
extern int force_compute_newfeatues;
bool compute_featues_onfly = false;
bool compute_motparams_onfly = false;

void parse_train_sequence(SequenceInfo& seqInf)
{
    QDir seqdir(QString::fromStdString(seqInf.groundtruthJSONfolder));

    if(!seqdir.exists())
    {
        std::cout << seqInf.groundtruthJSONfolder << " does not exist\n";
        return;
    }

    seqInf.imwidth = seqInf.imheight  = -1;

    QStringList filters;
    filters << "*.json" << "*.JSON" << "*.Json";
    seqdir.setNameFilters(filters);

    QStringList filelist = seqdir.entryList(QDir::Files, QDir::Name);

    double msec_per_frame = seqInf.msec_per_frame;                //frame interval in msec

    seqInf.track_from_id.clear();
    seqInf.frameinfo.clear();

    int np10 = -1;

    std::cout << seqInf.groundtruthJSONfolder << std::endl;

    //load pre-computed features if needed
    
    QString featurefolder = QString::fromStdString(seqInf.groundtruthJSONfolder) + "_objftres";
    featurefolder.remove('/');
    featurefolder.remove(':');
    featurefolder.remove('\\');
    featurefolder.replace(".", "_");
    featurefolder.replace(" ", "_");
    featurefolder = QString::fromStdString(featureStoreDir) + "/" + featurefolder;
                
    bool stored_features_found = false;
    bool features_updated = false;
    bool need_pre_computed_appfeatures = (!compute_featues_onfly) && (!is_online_features(appFeatureType())) 
        && appFeatureType() != NOAPP_STR && !appFeatureType().empty();
    bool need_to_loadfeatures = need_pre_computed_appfeatures || (seqInf.movingcamera && !compute_motparams_onfly);

    std::shared_ptr<TS::hFrameMotionEstimator> m_compensate;    //camera motion compensator
    if(seqInf.movingcamera && !compute_motparams_onfly)
    {
#ifdef useCuda
        m_compensate = std::shared_ptr<TS::hFrameMotionEstimator>(new TS::hFrameMotionEstimator(true));
#else
        m_compensate = std::shared_ptr<TS::hFrameMotionEstimator>(new TS::hFrameMotionEstimator(false));
#endif
        m_compensate->MaxLocalDisplace = 60;    //maximal allowed displacement
        m_compensate->SURFminHessian = 100;     //SURF threhsold (decrease it to have more SURF points)
        m_compensate->oldim_update_rate = 1;
        m_compensate->sort_keypoints_GPU = true;
        m_compensate->mindistScale = 1000000;   //no restriction on error, just trust the matching
        m_compensate->motion_model = TS::hFrameMotionEstimator::TRANSLATION;
    }

    int unlabled_cnt = 0;

    for(int i=0; i<filelist.size(); i++)
    {
        //std::cout << filelist.at(i).toStdString() << std::endl;

        int np = 100*i/filelist.size();
        if((np % 10)==0 && (np/10 > np10))
        {
            std::cout << np << "%.. done";
            std::cout << "\r" << std::flush;
            np10 = np /10;
        }

        //extract groundtruth positions
        std::vector<TPosition> tps;
        std::string image_path;
        parseJson_gt(seqInf.groundtruthJSONfolder + "/" + filelist.at(i).toStdString(), seqInf.imagefolder, tps, image_path);

        std::vector<TTrack> active_tracks;

        //assign time
        double tme = i*msec_per_frame;
        for(auto & p : tps)
        {
            p.time() = tme;
            p.org_bd() = p.bd();
        }

        TracksInfoAtTime tinf;
        tinf.time = tme;
        tinf.imfile = image_path;

        cv::Mat im;     //frame image

        QJsonObject ftjson;
        QString ftjsonfile = featurefolder + "/frame" + QString::number(i) + ".json";        

        bool need_save_features = false;           

        if(need_to_loadfeatures)
        {
            if(!loadobjectfromjsonfile(ftjsonfile, ftjson))
            {
                need_save_features = true;
            }
        }

        //compute camera motion if needed
        if(seqInf.movingcamera && !compute_motparams_onfly)
        {
            cv::Mat hmg;
            unsigned char model_reset;
            if(load_cammotion(hmg, model_reset,ftjson))
            {
                tinf.motparams = hmg;
                tinf.model_reset = model_reset;
            }
            else
            {
                //compute the transformation from the previous frame
                if(im.empty()) im = cv::imread(image_path);

                if(im.empty())
                {
                    std::cout << "could not open image file " << image_path << std::endl;
                }

                m_compensate->update_motion_model(im);
                tinf.motparams = m_compensate->motion_param();
                tinf.model_reset = m_compensate->model_reset();
                save_cammotion(m_compensate->motion_param(), m_compensate->model_reset(), ftjson);
                need_save_features = true;
            }
        }

        //compute object appearance features if needed
        if(need_pre_computed_appfeatures)
        {
            //try getting pre-computed features
            bool load_success = true;

            for(auto & p : tps)
            {
                //if(p.trackID() <0) continue;

                if(force_compute_newfeatues || !load_object_feature(p, ftjson))
                {
                    load_success = false;

                    if(im.empty()) im = cv::imread(p.imfile());

                    if(im.empty())
                    {
                        std::cout << "could not open image file " << p.imfile() << std::endl;
                    }
                }
                else
                {
                    if(!stored_features_found)
                    {
                        std::cout << "using stored features " << appFeatureType() << " in: " << featurefolder.toStdString() << std::endl;
                        stored_features_found = true;
                    }
                }
            }
            
            if(!load_success && !im.empty())
            {
                //compute features
                compute_object_appfeature_batch(im, tps);                

                for(auto & p : tps)
                {
                    if(p.trackID() <0) continue;
                    save_object_feature(p, ftjson);

                    need_save_features = true;
                }                
            }

        }

        //add position to tracks
        for(auto & p : tps)
        {
            if(p.trackID() <0)
            {
                //std::cout << "Error: no track id found\n";
                tinf.unlabeled_detects.push_back(p);
                unlabled_cnt++;
                continue;
            }

            if(seqInf.imwidth <0)
            {
                //try loading one image file
                im = cv::imread(p.imfile());
                if(im.empty())
                {
                    std::cout << "could not open image file " << p.imfile() << std::endl;
                }
                else
                {
                    seqInf.imwidth = im.cols;
                    seqInf.imheight = im.rows;
                }
            }

            if(seqInf.track_from_id.find(p.trackID()) == seqInf.track_from_id.end())
            {
                TTrack tt;
                tt.dt->ID = p.trackID();
                seqInf.track_from_id[tt.ID()] = tt;
            }

            seqInf.track_from_id[p.trackID()].addposition(p);
            active_tracks.push_back(seqInf.track_from_id[p.trackID()]);
        }


        for(auto & tt : active_tracks)
        {
            TrackPoint tpnt;
            tpnt.trck = tt;
            tpnt.ptr = tt.end();
            tpnt.ptr--;
            tpnt.frames_from_begin = tt.length();

            tinf.tps.push_back(tpnt);
            tinf.id2tckpnt[tt.ID()] = tpnt;
        }

        seqInf.frameinfo.push_back(tinf);
        seqInf.detectcount += tps.size();


        if(need_save_features)
        {
            QDir().mkpath(featurefolder);
            writeobjecttojsonfile(ftjsonfile, ftjson);
            features_updated = true;
        }
    }

    if(features_updated)
    {
        std::cout << "updatED feature folder (" << appFeatureType() << ") " << featurefolder.toStdString() << std::endl;
    }

    std::cout <<  "100%.. done\n";
    
    if(unlabled_cnt>0)
    {
        std::cout << unlabled_cnt << " unlabeled objects found\n";
    }
}

void parse_train_sequences(std::vector<SequenceInfo>& sequences)
{
    for(int s = 0; s < sequences.size(); s++)
    {
        parse_train_sequence(sequences[s]);
        std::cout << sequences[s].frameinfo.size() << " frames "
                  << sequences[s].track_from_id.size() << " trackIDs "
                  << sequences[s].detectcount << " detections" <<std::endl << std::endl;
    }
}

void parse_train_sequence_ptr(SequenceInfo* p)
{
    parse_train_sequence(*p);
}

void parse_train_sequences_concur(std::vector<SequenceInfo>& sequences)
{
    std::vector<QFuture<void>> f(sequences.size());

    for(int s = 0; s < sequences.size(); s++)
    {
        f[s] = QtConcurrent::run(parse_train_sequence_ptr, (SequenceInfo*)(&sequences[s]));
    }

    for(int s = 0; s < sequences.size(); s++)
    {
        f[s].waitForFinished();
    }
}


void read_sequence_from_json(QJsonObject qo, SequenceInfo& seqinf)
{    
    seqinf.groundtruthJSONfolder = qo["jsondir"].toString().toStdString();
    seqinf.imagefolder = qo["imagedir"].toString().toStdString();
   
    get_parameter_json(qo, "movingcamera", seqinf.movingcamera);
    get_parameter_json(qo, "sampling_weight", seqinf.sampling_weight);
    get_parameter_json(qo, "std_loc", seqinf.std_loc);
    get_parameter_json(qo, "std_size", seqinf.std_size);
    get_parameter_json(qo, "p_detect_fail", seqinf.p_detect_fail);
    get_parameter_json(qo, "p_occ", seqinf.p_occ);        
    get_parameter_json(qo, "msec_per_frame", seqinf.msec_per_frame);
    get_parameter_json(qo, "flips", seqinf.flipboxes);
    get_parameter_json(qo, "shift", seqinf.shiftboxes);
}

void read_sequences_from_json(QJsonObject root, QString qkey, std::vector<SequenceInfo>& seqinfs)
{        
    QJsonArray sarrays = root[qkey].toArray();
    
    std::vector<QJsonObject> seqobjs;
    
    foreach (const QJsonValue & f, sarrays)
    {
        QJsonObject qo = f.toObject();

        if(qo["datasetjson"].isNull())
        {
            seqobjs.push_back(qo);            
        }
        else
        {
            std::string datasetjsonfile = qo["datasetjson"].toString().toStdString();
            QJsonObject datjson;
            load_json(datasetjsonfile, datjson);
            QJsonArray subsarrays = datjson["sequences"].toArray();
            
            foreach (const QJsonValue & sf, subsarrays)
            {
                QJsonObject sqo = sf.toObject();
                
                if(!qo["sampling_weight"].isNull())
                {
                    sqo["sampling_weight"] = qo["sampling_weight"].toDouble();
                }
                
                seqobjs.push_back(sqo);                
            }
        }
    }
    
    seqinfs.clear();
    for(auto& qo : seqobjs)
    {
        SequenceInfo seqinf;
        read_sequence_from_json(qo, seqinf);   
        
        seqinfs.push_back(seqinf);
    }
}

std::shared_ptr<SequenceInfo> read_vidsnap_from_json(QJsonObject qo, std::vector<VideoSnapInfo>& vs)
{
    vs.clear();
    std::shared_ptr<SequenceInfo> seqinf(new SequenceInfo);
    
    read_sequence_from_json(qo, *seqinf);
    
    std::vector<int> startframes;
    
    QJsonArray sfarrays = qo["startframes"].toArray();
    
    foreach (const QJsonValue & f, sfarrays)
    {        
        int start_f = f.toInt();
        //std::cout << "start_f=" << start_f << std::endl;
        
        VideoSnapInfo vsinf;
        vsinf.segInf = seqinf;
        vsinf.startframe = start_f;
        
        vs.push_back(vsinf);
    }
    
    return seqinf;
}

