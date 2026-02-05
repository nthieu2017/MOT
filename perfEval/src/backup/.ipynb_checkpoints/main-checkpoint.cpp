#include <QCommandLineParser>
#include <QDir>
#include <iostream>
#include <QJsonDocument>
#include <QJsonArray>
#include <QJsonObject>
#include <memory>

#include "hungarian.h"

int parseJsonDetect(std::string jsonfile, QJsonObject& framedata, std::vector<QJsonObject>& objects)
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
    framedata = d.object();

    QJsonValue image_name = framedata["imageName"];

    if(!image_name.isNull() )
    {
        QJsonValue objval = framedata["object"];
        if(!objval.isNull())
        {
            if(objval.isArray())
            {
                QJsonArray detects = objval.toArray();

                for(int i=0; i< detects.size(); i++)
                {
                    objects.push_back(detects[i].toObject());
                }
            }
            else
            {
                objects.push_back(objval.toObject());
            }
        }
    }

    return 0;
}

int parseJsonTrackResult(std::string jsonfile, QJsonObject& framedata, std::vector<QJsonObject>& objects)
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
    framedata = d.object();

    QJsonValue objval = framedata["object"];
    if(!objval.isNull())
    {
        if(objval.isArray())
        {
            QJsonArray detects = objval.toArray();

            for(int i=0; i< detects.size(); i++)
            {
                objects.push_back(detects[i].toObject());
            }
        }
        else
        {
            objects.push_back(objval.toObject());
        }
    }

    return 0;
}

struct Occlusion
{
    int track_id;
    int start_frame;
    int duration;
    int reacquired = 0;
};

struct IDSwitch
{
    int old_resid, new_resid;
    int frame;

    QJsonObject resobj;
};

struct MissedTarget
{
    QJsonObject gtobj;
    int frame;
};

struct FalseAlarm
{
    QJsonObject resobj;
    int frame;
};

typedef std::shared_ptr<Occlusion> OcclusionPtr;

struct ResGtTrackAssigment
{
    int resID;
    int gtID;
    OcclusionPtr occ = 0;
    int count = 0;
};

typedef  std::shared_ptr<ResGtTrackAssigment> ResGtTrackAssigmentPtr;

float IoU(float xa1, float ya1, float xa2, float ya2, float xb1, float yb1, float xb2, float yb2)
{
    if(xa2 <= xb1 || xb2 <= xa1 || ya2 <= yb1 || yb2 <= ya1 ) return 0;

    float x1 = xa1 > xb1 ? xa1 :  xb1;
    float x2 = xa2 < xb2 ? xa2 :  xb2;
    float y1 = ya1 > yb1 ? ya1 :  yb1;
    float y2 = ya2 < yb2 ? ya2 :  yb2;

    float overlapArea = (x2 - x1)*(y2 - y1);

    float boxaArea = (xa2 - xa1)*(ya2 - ya1);
    float boxbArea = (xb2 - xb1)*(yb2 - yb1);

    float unionArea = boxaArea + boxbArea - overlapArea;

    return  overlapArea/unionArea;
}

void match_result_gt(const std::vector<QJsonObject>& resobjects, const std::vector<QJsonObject>& gtobjects, double iouthr,
                     std::map<int,int>& res2gt, std::vector<int>& misdetectidx, std::vector<int>& falsealarmidx)
{
    res2gt.clear();
    falsealarmidx.clear();
    misdetectidx.clear();

    if(resobjects.size()==0 || gtobjects.size()==0)
    {
        for (int j=0; j< gtobjects.size(); j++)
        {
            misdetectidx.push_back(j);
        }

        for (int i=0; i< resobjects.size(); i++)
        {
            falsealarmidx.push_back(i);
        }

        return;
    }

    cv::Mat iou(resobjects.size(), gtobjects.size(), CV_64F);

    //compute the overlaps
    for (int i=0; i< resobjects.size(); i++)
    {
        for (int j=0; j< gtobjects.size(); j++)
        {
            QJsonObject a = resobjects[i]["bndBox"].toObject();
            float xa1 = a["xmin"].toDouble();
            float ya1 = a["ymin"].toDouble();
            float xa2 = a["xmax"].toDouble();
            float ya2 = a["ymax"].toDouble();

            QJsonObject b = gtobjects[j]["bndBox"].toObject();
            float xb1 = b["xmin"].toDouble();
            float yb1 = b["ymin"].toDouble();
            float xb2 = b["xmax"].toDouble();
            float yb2 = b["ymax"].toDouble();

            iou.at<double>(i,j) = -IoU(xa1, ya1, xa2, ya2, xb1, yb1, xb2, yb2);
        }
    }    

    //matching
    std::vector<int> r2gmap;
    hungarian_cv(iou, r2gmap);

    std::vector<int> gttaken(gtobjects.size());
    for (int j=0; j< gtobjects.size(); j++) gttaken[j] = 0;

    for (int i=0; i< resobjects.size(); i++)
    {
        int j = r2gmap[i];
        if(j< gtobjects.size() && iou.at<double>(i,j) < -iouthr)
        {
            res2gt[i] = j;
            gttaken[j] = 1;
        }
        else
        {
            falsealarmidx.push_back(i);
        }
    }

    for (int j=0; j< gtobjects.size(); j++)
    {
        if(!gttaken[j])
        {
            misdetectidx.push_back(j);
        }
    }

}

void drawbndbox(cv::Mat& im, QJsonObject obj, const cv::Scalar& color, int rectthick, bool showid=false, std::string _text="")
{
    QJsonObject b = obj["bndBox"].toObject();

    int xmin = b["xmin"].toDouble();
    int ymin = b["ymin"].toDouble();
    int xmax = b["xmax"].toDouble();
    int ymax = b["ymax"].toDouble();

    cv::rectangle(im, cv::Point(xmin,ymin), cv::Point(xmax,ymax), color, rectthick);

    if(showid || _text.length()>0)
    {
        std::stringstream ss;
        if(showid)
        {
            ss << (obj["trackID"].toInt()%100);
        }
        if(_text.length() > 0)
        {
            ss << " " << _text;
        }
        double fontScale = 0.0015*im.rows;
        cv::putText(im, ss.str() , cv::Point(xmin, ymin-8),cv::FONT_HERSHEY_PLAIN,fontScale,color,rectthick);
    }
}

void getcolorcode(int id, int &R, int &G, int &B)
{
    //1=Red; 2=Green; 3=Yellow; 4: Blue
    if((id&7)==0)
    {
        B = R = 128; G = 255;
    }
    else
    {
                            if((id & 4) >0)
                            {
                                B = 255;
                            }
                            else
                            {
                                B = 0;
                            }

                            if((id & 2) >0)
                            {
                                G = 255;
                            }
                            else
                            {
                                G = 0;
                            }

                            if((id & 1) >0)
                            {
                                R = 255;
                            }
                            else
                            {
                                R = 0;
                            }
    }
}


int main(int argc, char *argv[])
{
    QCoreApplication app(argc, argv);

    QCommandLineParser parser;
    parser.addHelpOption();

    parser.addPositionalArgument("groundtruth_dir", "directory of groundtruth json files");
    parser.addPositionalArgument("result_dir", "directory of result json files");

    QCommandLineOption dgtOption("dgt", "use only groundtruth that are detected in the result");
    parser.addOption(dgtOption);
    
    QCommandLineOption gtvisthrOption("gtvisthr", "visibility thrshold", "value","0.6");
    parser.addOption(gtvisthrOption);
    
    QCommandLineOption idstatOption("id", "output id swaps/changes");
    parser.addOption(idstatOption);

    QCommandLineOption occOption("occ", "output occlusion stats");
    parser.addOption(occOption);
    
    QCommandLineOption skipobjerrOption("skipobjerr", "skip counting object assigment error");
    parser.addOption(skipobjerrOption);

    QCommandLineOption mafOption("maf", "output stats of missed and false alarms");
    parser.addOption(mafOption);

    QCommandLineOption detailOption("detail", "output details of each event");
    parser.addOption(detailOption);

    QCommandLineOption showgtOption("gt", "show groundtruth for the given frame");
    parser.addOption(showgtOption);

    QCommandLineOption showresOption("res", "show tracking results for the given frame");
    parser.addOption(showresOption);

    QCommandLineOption imdirOption("imdir", "directory containing image frames.", "string","");
    parser.addOption(imdirOption);

    QCommandLineOption iouOption("miniou", "min iou for matching groundtruth and result.", "valur","0.4");
    parser.addOption(iouOption);

    QCommandLineOption visOption("vis", "visualize events for the given frames.", "list of framenumbers","-1");
    parser.addOption(visOption);

    QCommandLineOption startframeOption("start", "start frame", "framenumber","-1");
    parser.addOption(startframeOption);

    QCommandLineOption endframeOption("end", "end frame", "framenumber","-1");
    parser.addOption(endframeOption);

    parser.process(app);

    const QStringList positionalArguments = parser.positionalArguments();

    if(positionalArguments.size()<2)
    {
        std::cerr << "Not enough inputs. Type \"" << std::string(argv[0]) << " --help\" for further usage information.\n";
        return 0;
    }

    std::string groundtruthJSONfolder = positionalArguments[0].toStdString();    //"D:/Hieu/Boeing/project2019/TargetSearch/black car follow 2/annotations";
    std::string resJSONfolder = positionalArguments[1].toStdString();                //"D:/Hieu/Boeing/project2019/TargetSearch/black car follow 2/output/json";
    bool showidstat = parser.isSet(idstatOption);
    bool showoccstat = parser.isSet(occOption);
    bool showdetail = parser.isSet(detailOption);
    bool showmaf = parser.isSet(mafOption);
    bool showgt =  parser.isSet(showgtOption);
    bool showres =  parser.isSet(showresOption);
    bool skipobjerr = parser.isSet(skipobjerrOption);

    std::string imdir = groundtruthJSONfolder + "/..";

    if(parser.isSet(imdirOption))
    {
        imdir = parser.value(imdirOption).toStdString().c_str();
    }

    std::istringstream iss(parser.value(visOption).toStdString());
    std::set<int> visframes;
    if(parser.isSet(visOption))
    {
        while (!iss.eof())
        {
            int x;
            iss >> x;
            if(!iss.fail())
            {
                visframes.insert(x);
            }
        }
    }

    //check if groundtruth directory exists
    QDir gtdir(QString::fromStdString(groundtruthJSONfolder));

    if(!gtdir.exists())
    {
        std::cout << groundtruthJSONfolder << " does not exist\n";
        return -1;
    }

    QStringList filters;
    filters << "*.json" << "*.JSON" << "*.Json";

    gtdir.setNameFilters(filters);
    QStringList filelist = gtdir.entryList(QDir::Files, QDir::Name);

    //check if the result directory exists
    QDir resdir(QString::fromStdString(resJSONfolder));
    if(!resdir.exists())
    {
        std::cout << resJSONfolder << " does not exist\n";
        return -1;
    }

    std::map<int, int> track_status;        //groundtruth targets' presence status

    std::list<OcclusionPtr> occlist;
    std::map<int, OcclusionPtr> current_occs;

    std::map<int, std::map<int,ResGtTrackAssigmentPtr>> res2gtID, gt2resID;     //info of all result-grountruth assigned pairs
    std::vector<ResGtTrackAssigmentPtr> resgt_pairs;                     //repository of all result-grountruth assignments

    std::map<int, int> current_gt2res, current_res2gt;      //cutrent result-grountruth assigments    

    std::list<IDSwitch> idswlist;
    std::vector<IDSwitch> idchanges;

    std::vector<MissedTarget> missedtargets;
    std::vector<FalseAlarm> falsealarms;

    double iouthr = 0.4;
    if(parser.isSet(iouOption))
    {
        iouthr = parser.value(iouOption).toDouble();
    }

    int start_f = 0;
    if(parser.isSet(startframeOption))
    {
        start_f = parser.value(startframeOption).toInt();
    }
    int end_f = filelist.size()-1;
    if(parser.isSet(endframeOption))
    {
        end_f = parser.value(endframeOption).toInt();
    }

    if(showgt)
    {
        for(auto &i : visframes)
        {
            QJsonObject gtframedata;
            std::vector<QJsonObject> gtobjects;
            parseJsonDetect(groundtruthJSONfolder + "/" + filelist.at(i).toStdString(), gtframedata, gtobjects);

            std::stringstream ss;
            ss << imdir << "/" << gtframedata["imageName"].toString().toStdString();
            cv::Mat im  =cv::imread(ss.str());
            if(im.empty())
            {
                std::cout << "Error reading image file " << ss.str() << std::endl;
            }
            else
            {
                for(auto & gt: gtobjects)
                {
                    drawbndbox(im, gt, cv::Scalar(0,255,0), 1, 1);
                }
            }

            ss.str("");
            ss << "gt" << i << ".png";
            cv::imwrite(ss.str(), im);
        }

        return 0;
    }

    if(showres)
    {
        for(auto &i : visframes)
        {
            QJsonObject resframedata;
            std::vector<QJsonObject> resobjects;
            int r = parseJsonTrackResult(resJSONfolder + "/track_" + filelist.at(i).toStdString(), resframedata, resobjects);
            if(r==-1)
            {
                //in case groundtruth is provided as input
                r = parseJsonDetect(resJSONfolder + "/"+ filelist.at(i).toStdString(), resframedata, resobjects);
                if(r==-1) break;
            }

            QJsonObject gtframedata;
            std::vector<QJsonObject> gtobjects;
            parseJsonDetect(groundtruthJSONfolder + "/" + filelist.at(i).toStdString(), gtframedata, gtobjects);

            std::stringstream ss;
            ss << imdir << "/" << gtframedata["imageName"].toString().toStdString();
            cv::Mat im  =cv::imread(ss.str());

            if(im.empty())
            {
                std::cout << "Error reading image file " << ss.str() << std::endl;
            }
            else
            {
                for(auto & rs: resobjects)
                {
                    int R,G,B;
                    getcolorcode(rs["trackID"].toInt(), R, G, B);

                    drawbndbox(im, rs, cv::Scalar(R,G,B), 1, 1);
                }
            }

            ss.str("");
            ss << "trckres" << i << ".png";
            cv::imwrite(ss.str(), im);
        }

        return 0;
    }

    
    //count occlusions
    int gtcount = 0;
    int ndetects = 0;
    int npairs = 0;
    int np10 = -1;
    for(int i=0; i<filelist.size(); i++)
    {
        //std::cout << filelist.at(i).toStdString() << std::endl;
        
        //gather information of groundtruth objects
        QJsonObject gtframedata;
        std::vector<QJsonObject> gtobjects;        
        parseJsonDetect(groundtruthJSONfolder + "/" + filelist.at(i).toStdString(), gtframedata, gtobjects);

        //gather information of detected and tracked objects
        QJsonObject resframedata;
        std::vector<QJsonObject> resobjects;
        int r = parseJsonTrackResult(resJSONfolder + "/track_" + filelist.at(i).toStdString(), resframedata, resobjects);
        if(r==-1)
        {
            //in case groundtruth is provided as input
            r = parseJsonDetect(resJSONfolder + "/"+ filelist.at(i).toStdString(), resframedata, resobjects);
            if(r==-1) break;
        }
        
        //matching results with groundtruth objects
        std::map<int, int> thisframe_res2gt;
        std::vector<int> misdetectidx,  falsealarmidx;
        match_result_gt(resobjects, gtobjects, iouthr, thisframe_res2gt, misdetectidx, falsealarmidx);

        //std::cout << resobjects.size() << " objects " << gtobjects.size() << " groundtruth " << thisframe_res2gt.size() << " matches "
        //                     << misdetectidx.size() << " missed " << falsealarmidx.size() << " false alarms" << std::endl;

        //define groundtruth objects for counting occlusions
        std::vector<QJsonObject> gtobjs;
        if(parser.isSet(dgtOption))
        {
            //use only groundtruth that are matched with the results
            for(auto & r2t : thisframe_res2gt)
            {
                gtobjs.push_back(gtobjects[r2t.second]);
            }
        }
        else
        {
            if(parser.isSet(gtvisthrOption))
            {
                //use only groundtruth with high enough visibility
                double gtvisibthr = parser.value(gtvisthrOption).toDouble();
                for(auto & obj : gtobjects)
                {
                    if(!obj["visible"].isNull())
                    {
                        if(obj["visible"].toDouble() < gtvisibthr)
                        {
                            continue;
                        }
                    }
                    gtobjs.push_back(obj);
                }
            }
            else
            {
                gtobjs = gtobjects;
            }
        }
        
        //gather information of groundtruth occlusions
        std::map<int, int> track_status_old = track_status;

        for(auto & tt : track_status)
        {
            track_status[tt.first] = 0;
        }

        for(auto & obj : gtobjs)
        {
            int track_id = obj["trackID"].toInt();
            track_status[track_id] = 1;         //present
        }

        for(auto & tt : track_status)
        {
            int tr_id = tt.first;

            if(tt.second == 0 && track_status_old[tr_id] == 1)
            {                
                //occlusion started
                OcclusionPtr po(new Occlusion);
                po->track_id = tr_id;
                po->start_frame = i;
                po->duration = 0;

                current_occs[tr_id] = po;

                //associate this occlusion to all relevant result-groundtruth pairs
                for(auto & g2r : gt2resID[tr_id])
                {
                    g2r.second->occ = po;
                }

            }

            if(tt.second == 1 && current_occs.find(tr_id) != current_occs.end())
            {
                //occlusion ended
                OcclusionPtr po = current_occs[tr_id];
                po->duration = i - po->start_frame;
                occlist.push_back(po);

                current_occs.erase(tr_id);
            }
        }

        //compute stats of result-groundtruth assigments
        std::vector<IDSwitch> idsws;
        std::vector<IDSwitch> idchs;

        for(auto & r2t : thisframe_res2gt)
        {            
            int resid = resobjects[r2t.first]["trackID"].toInt();
            int gtid = gtobjects[r2t.second]["trackID"].toInt();

            //saving information of result-groundtruth assigments
            if(res2gtID[resid].find(gtid) == res2gtID[resid].end())
            {
                ResGtTrackAssigmentPtr rgp(new ResGtTrackAssigment);
                rgp->resID = resid;
                rgp->gtID = gtid;
                
                res2gtID[resid][gtid] = rgp;
                gt2resID[gtid][resid] = rgp;
                
                resgt_pairs.push_back(rgp);
            }
            
            //increase the count of this assignment
            res2gtID[resid][gtid]->count++;

            //if this result-groundtruth pair has been in an occlusion before
            //then that occlusion is considered recovered
            OcclusionPtr opt = res2gtID[resid][gtid]->occ;
            if(opt && opt->reacquired == 0)
            {
                opt->reacquired = 1;
                //oclusion recovered
            }

            //check for id change (the groundtruth object had a different id)
            //in this case multiple ids are assigned to the same groundtruth object
            if(current_gt2res.find(gtid) != current_gt2res.end())
            {
                if(current_gt2res[gtid] != resid)
                {
                    IDSwitch idc;
                    idc.frame = i;
                    idc.resobj = resobjects[r2t.first];
                    idc.new_resid = resid;
                    idc.old_resid = current_gt2res[gtid];
                    idchanges.push_back(idc);
                    idchs.push_back(idc);
                }
            }

            //check for id switches (the result id had been assigned to a different groundtruth object)
            //in this case multiple groundthruth objects are assigned the same id
            if(current_res2gt.find(resid) != current_res2gt.end())
            {
                if(current_res2gt[resid] != gtid)
                {                    
                    IDSwitch ids;
                    if(current_gt2res.find(gtid) != current_gt2res.end())
                    {
                        //the groundtruth object already had been assigned an id
                        ids.old_resid = current_gt2res[gtid];
                    }
                    else
                    {
                        //the groundtruth object has never been assigned an id
                        ids.old_resid = -1;
                    }

                    ids.new_resid = resid;
                    ids.frame = i;

                    ids.resobj = resobjects[r2t.first];

                    idswlist.push_back(ids);
                    idsws.push_back(ids);
                }
            }

            current_gt2res[gtid] = resid;
            current_res2gt[resid] = gtid;

        }

        for(auto & k: misdetectidx)
        {
            MissedTarget mt;
            mt.frame = i;
            mt.gtobj = gtobjects[k];

            missedtargets.push_back(mt);
        }

        for(auto & k: falsealarmidx)
        {
            FalseAlarm fa;
            fa.frame = i;
            fa.resobj = resobjects[k];

            falsealarms.push_back(fa);
        }

        gtcount += gtobjects.size();
        ndetects += resobjects.size();
        npairs += thisframe_res2gt.size();

        //visualization
        if(visframes.find(i) != visframes.end())
        {
            std::stringstream ss;
            ss << imdir << "/" << gtframedata["imageName"].toString().toStdString();
            cv::Mat im  =cv::imread(ss.str());
            if(im.empty())
            {
                std::cout << "Error reading image file " << ss.str() << std::endl;
            }
            else
            {
                if(showmaf)
                {
                    for(auto & gt: gtobjects)
                    {
                        drawbndbox(im, gt, cv::Scalar(0,255,0), 1);
                    }

                    for(auto & k: misdetectidx)
                    {
                        drawbndbox(im, gtobjects[k], cv::Scalar(0,255,255), 1);
                    }

                    for(auto & k: falsealarmidx)
                    {
                        drawbndbox(im, resobjects[k], cv::Scalar(0,0,255), 1,1);
                    }
                }

                if(showidstat)
                {
                    for(auto& idc: idchs)
                    {
                        std::stringstream ss;
                        ss << idc.old_resid << " ->" << idc.new_resid;
                        drawbndbox(im, idc.resobj, cv::Scalar(0,255,255), 1, 0, ss.str());
                    }

                    for(auto& ids: idsws)
                    {
                        std::stringstream ss;
                        ss << ids.old_resid << "<->" << ids.new_resid;
                        drawbndbox(im, ids.resobj, cv::Scalar(0,0,255), 1, 0, ss.str());
                    }
                }
                ss.str("");
                ss << "imout" << i << ".png";
                cv::imwrite(ss.str(), im);
            }
        }

        int np = 100*i/filelist.size();
        if((np % 10)==0 && (np/10 > np10))
        {            
            std::cout << np << "%.. done";
            if(np<90)
                std::cout << "\r" << std::flush;
            else
                std::cout << std::endl;
            np10 = np /10;
        }
    }
    
    //count recovered occlusions
    int noccrecovered = 0;
    int nocclusions = occlist.size();
    for(auto& oc : occlist)
    {
        if(oc->reacquired)
        {
            noccrecovered++;
        }
    }
    
    //count result track impurity
    double res_impurity = 0;
    std::set<int> pure_res_ids;
    for(auto& t: res2gtID)
    {
        double sp = 0;
        std::vector<double> pcnt;
        for(auto & mp: t.second)
        {
            pcnt.push_back(mp.second->count);
            sp += mp.second->count;
        }
        
        double imprt = 0;
        for(auto& pc : pcnt)
        {
            double p = pc/sp;            
            imprt += p == 1 ? 0 : -p*log(p);
        }                           
        res_impurity += imprt*sp/npairs; 
        
        if(imprt==0) pure_res_ids.insert(t.first);     
    }
    
    //count grundtruth track impurity
    double gt_impurity = 0;
    int success_tracks = 0;
    for(auto& t: gt2resID)
    {
        double sp = 0;
        std::vector<double> pcnt;
        for(auto & mp: t.second)
        {
            pcnt.push_back(mp.second->count);
            sp += mp.second->count;
        }
        
        double imprt = 0;
        for(auto& pc : pcnt)
        {
            double p = pc/sp;            
            imprt += p == 1 ? 0 : -p*log(p);
        }                           
        gt_impurity += imprt*sp/npairs;   
        
        if(imprt==0)
        {
            int res_id = t.second.begin()->first;
            if(pure_res_ids.find(res_id) != pure_res_ids.end())
            {
                success_tracks++;
            }
        }
    }
    double success_track_rate = success_tracks / (double) gt2resID.size();
    
    //compute number of detections that are assigned to correct track (defined by matching results tracks to groundtruth tracks)
    int nsuccess_obj = 0;
    if(!skipobjerr)
    {
        int nres = res2gtID.size();
        int ngt = gt2resID.size();
        
        //compute map of ids result and groundtruth tracks to the index
        std::map<int,int> res2idx, gt2idx;
        std::vector<int> idx2res, idx2gt;
        auto pres = res2gtID.begin();
        for(int i=0; i<nres; i++, pres++)
        {
            res2idx[pres->first] = i;
            idx2res.push_back(pres->first);
        }
        auto pgt = gt2resID.begin();
        for(int j=0; j<ngt; j++, pgt++)
        {
            gt2idx[pgt->first] = j;
            idx2gt.push_back(pgt->first);
        }
        cv::Mat res2gt_mat = cv::Mat::zeros(nres, ngt, CV_64F);
        
        for(auto& rgt :resgt_pairs)
        {
            int i = res2idx[rgt->resID];
            int j = gt2idx[rgt->gtID];
            res2gt_mat.at<double>(i, j) = -rgt->count;
        }
        
        std::cout << "hungarian matching of " << nres << " result tracks to " << ngt << " groundtruth tracks \n";
        std::vector<int> r2g_idx;
        std::map<int,int> r2g;
        hungarian_cv(res2gt_mat, r2g_idx);
        for(int i=0; i<nres; i++)
        {
            if(r2g_idx[i] < ngt)
            {
                //std::cout << res_idx[i] << " -> " << gt_idx[r2g_idx[i]] << std::endl;
                r2g[idx2res[i]] = idx2gt[r2g_idx[i]];
            }
            //    else
            //    {
            //        std::cout << res_idx[i] << " -> new " << std::endl;
            //   }
        }
        
        for(auto& rgt :resgt_pairs)
        {
            if(r2g[rgt->resID] == rgt->gtID)
            {
                nsuccess_obj+= rgt->count;
            }
        }
    }

    //output
    if(showoccstat)
    {
        if(showdetail) std::cout << "track_id    start    duration   recovered" << std::endl;
        for(auto& oc : occlist)
        {
            if(showdetail && oc->start_frame >= start_f && oc->start_frame <= end_f)
            {
                std::cout << std::setw(8) << oc->track_id << std::setw(8) << oc->start_frame << std::setw(10) << oc->duration << std::setw(10) << oc->reacquired << std::endl;
            }
        }

        std::cout << "occlusions  recovered\n";
        std::cout <<std::setw(8) << occlist.size() << std::setw(10) << noccrecovered << std::endl;
    }

    if(showmaf)
    {
        std::cout << "miss-detects:" << missedtargets.size() << std::endl;
        if(showdetail)
        {
            std::cout << " frame    gt_id     box\n";
            for(auto &mt : missedtargets)
            {
                if(mt.frame >= start_f && mt.frame <= end_f)
                {
                    QJsonObject b = mt.gtobj["bndBox"].toObject();
                    int xb1 = b["xmin"].toInt();
                    int yb1 = b["ymin"].toInt();
                    int xb2 = b["xmax"].toInt();
                    int yb2 = b["ymax"].toInt();

                    std::cout << std::setw(8) << mt.frame << std::setw(8) << mt.gtobj["trackID"].toInt()
                              << "  " << xb1 << "  " << yb1 << "  " << xb2 << "  " << yb2 << std::endl;
                }
            }
            std::cout << "\n";
        }

        std::cout << "false alarms:" << falsealarms.size() << std::endl;
        if(showdetail)
        {
            std::cout << " frame    res_id\n";
            for(auto & fa : falsealarms)
            {
                if(fa.frame >= start_f && fa.frame <= end_f)
                {
                    std::cout << std::setw(8) << fa.frame << std::setw(8) << fa.resobj["trackID"].toInt() << std::endl;
                }
            }
        }

        std::cout << "MOTA=" << (int)(100 - 100.0*(falsealarms.size()  + missedtargets.size() + idchanges.size())/gtcount) << "%\n";
    }

    if(showidstat)
    {
        std::cout << "id changes:" << idchanges.size() << std::endl;
        if(showdetail)
        {
            std::cout << "   frame     old_id     new_id" << std::endl;
            for(auto& idc: idchanges)
            {
                if(idc.frame >= start_f && idc.frame <= end_f)
                {
                    std::cout << std::setw(8) << idc.frame << " " << std::setw(8) << idc.old_resid << "->" << std::setw(8) << idc.new_resid << std::endl;
                }
            }
        }

        std::cout << "id switches:" << idswlist.size() << std::endl;

        if(showdetail)
        {
            std::cout << "   frame     old_id     new_id" << std::endl;
            for(auto& ids: idswlist)
            {
                if(ids.frame >= start_f && ids.frame <= end_f)
                {
                    std::cout << std::setw(8) << ids.frame << " " << std::setw(8) << ids.old_resid << " <-> " << std::setw(8) << ids.new_resid << std::endl;
                }
            }
        }
    }
    
    std::cout
            << "       obj err"
            << "    occ failed"
            << "    g-impurity"
            << "    r-impurity"
            << "     track err"
            << "     ID change"
            << "     ID switch"
            << std::endl;   
        std::cout
            << std::setw(14) << 100*(1 - nsuccess_obj / (double) ndetects)
            << std::setw(14) << 100*(1 - noccrecovered/ (double) nocclusions)
            << std::setw(14) << exp(gt_impurity)
            << std::setw(14) << exp(res_impurity)
            << std::setw(14) << 100*(1 - success_track_rate)
            << std::setw(14) << 100*(idchanges.size() / (double) ndetects)
            << std::setw(14) << 100*(idswlist.size() / (double) ndetects)
            << std::endl;                      
}
