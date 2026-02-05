#include "perfeval.h"
#include "opencv2/opencv.hpp"
#include "hungarian.h"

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


void trackset_perfeval(std::vector<float> xins, int indim, std::vector<int> mapx, std::vector<int> i2c_map, 
                       std::vector<int> labin, double timestep, TrackingPerformanceStats& trPSt)
{
    //compute the assigment errors for object pairs
    long long int nc = 0, fn = 0, fp =0, gtp = 0;
    int nobj = i2c_map.size();
    float lastftime;
    for(int i =0; i< nobj; i++)
    {
        for(int j = i+1; j<nobj; j++)
        {
            if (labin[mapx[i]] == labin[mapx[j]])
            {
                gtp ++;              //groundtruth positives
                if(i2c_map[i] != i2c_map[j])
                {
                    fn++;
                }
            }
            else if(i2c_map[i] == i2c_map[j] )
            {
                fp++;
            }
            nc++;
        }
        
        //determine time of the last frame
        if(i==0)
        {
            lastftime = xins[mapx[i]*indim];
        }
        else if(xins[mapx[i]*indim] > lastftime)
        {
            lastftime = xins[mapx[i]*indim];
        }
    }
    
    //compute last-frame query error
    //std::cout << "lastftime=" << lastftime << std::endl;
    std::vector<int> lastfindxs;
    
    for(int i =0; i< nobj; i++)
    {
        //determine the objects in the last frame
        if (xins[mapx[i]*indim] == lastftime)
        {                    
            lastfindxs.push_back(i);
        }
    }
    int nq = lastfindxs.size();
    int qcorrect_detects = 0, qclass_err = 0, qndeclared = 0;
    if(nq>0)
    {
        std::map<int, int> lastf_gt_labels, lastf_declared_labels;
        for (int q=0; q <nq; q++)
        {
            int i = lastfindxs[q];
            lastf_gt_labels[labin[mapx[i]] ]= q;
            lastf_declared_labels[i2c_map[i]] = q;
        }

        for(int i =0; i< nobj; i++)
        {
            int gtlab = labin[mapx[i]];
            int target_label = lastf_gt_labels.find(gtlab) == lastf_gt_labels.end() ? -1 : lastf_gt_labels[gtlab];
            int clab = i2c_map[i];
            int declares_label = lastf_declared_labels.find(clab) == lastf_declared_labels.end() ? -1 : lastf_declared_labels[clab];

            if(target_label != declares_label)
            {
                qclass_err++;
            }

            if (declares_label >=0)
            {
                qndeclared++;

                if(target_label == declares_label)
                {
                    qcorrect_detects++;
                }
            }    
        }
        //std::cout << "qclass_err=" << qclass_err << " nobj=" << nobj << std::endl;
    }
    
    trPSt.nobj = nobj;
    trPSt.nobjpairs = nc;
    trPSt.false_negative_pairs = fn;
    trPSt.false_positive_pairs = fp;
    trPSt.groundtruth_postive_pairs = gtp;
    
    trPSt.nobj_lastframe = nq;
    trPSt.lastframeclass_error = qclass_err;
        
    //compute the id switches and occlusion handling
    std::map<int, int> track_status;        //groundtruth targets' presence status
    
    std::list<OcclusionPtr> occlist;
    std::map<int, OcclusionPtr> current_occs;

    std::map<int, std::map<int,ResGtTrackAssigmentPtr>> res2gtID, gt2resID;     //info of all result-grountruth assigned pairs
    std::vector<ResGtTrackAssigmentPtr> resgt_pairs;                     //repository of all result-grountruth assignments

    std::map<int, int> current_gt2res, current_res2gt;      //cutrent result-grountruth assigments    

    std::list<IDSwitch> idswlist;
    std::vector<IDSwitch> idchanges;
    
    struct DObject
    {
        int gt_id;
        int t_id;
        int frame;
    };
    
    std::map<int, std::vector<DObject>>  obj_per_time;
    for(int i=0; i< i2c_map.size(); i++)
    {
        DObject obj;
        obj.t_id = i2c_map[i];
        obj.gt_id = labin[mapx[i]];   
        int f = (int)(0.5 + xins[mapx[i]*indim]/timestep);
        obj.frame = f;                  
        
        obj_per_time[f].push_back(obj);
    }
    
                
    //count occlusions
    int start_f = obj_per_time.begin()->first;
    int end_f = obj_per_time.rbegin()->first;
    
    for(int i = start_f; i<= end_f; i++)
    {                
        //gather information of groundtruth occlusions
        std::map<int, int> track_status_old = track_status;

        for(auto & tt : track_status)
        {
            track_status[tt.first] = 0;
        }
        
        std::vector<DObject> objvec;
        
        if(obj_per_time.find(i) != obj_per_time.end())
        {
            objvec = obj_per_time[i];
        }

        for(auto & obj : objvec)
        {
            int gttrack_id = obj.gt_id;
            track_status[gttrack_id] = 1;         //present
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


        std::vector<IDSwitch> idsws;
        std::vector<IDSwitch> idchs;
        
        for(auto & obj : objvec)
        {            
            int resid = obj.t_id;
            int gtid = obj.gt_id;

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
                    //idc.resobj = resobjects[r2t.first];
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
                    //ids.resobj = resobjects[r2t.first];

                    idswlist.push_back(ids);
                    idsws.push_back(ids);
                }
            }

            current_gt2res[gtid] = resid;
            current_res2gt[resid] = gtid;

        }            
    } 
    
    const int nres = res2gtID.size();
    const int ngt = gt2resID.size();
    trPSt.nres_tracks = nres;
    trPSt.ngt_tracks = ngt;
    
    //count recovered occlusions
    int noccrecovered = 0;
    for(auto& oc : occlist)
    {
        if(oc->reacquired)
        {
            noccrecovered++;
        }
    }
    
    trPSt.nocclusions = occlist.size();
    trPSt.occlusion_recovered = noccrecovered;
    trPSt.id_changes = idchanges.size();
    trPSt.id_switches = idswlist.size();
    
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
        res_impurity += imprt*sp/nobj; 
        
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
        gt_impurity += imprt*sp/nobj;   
        
        if(imprt==0)
        {
            int res_id = t.second.begin()->first;
            if(pure_res_ids.find(res_id) != pure_res_ids.end())
            {
                success_tracks++;
            }
        }
    }
    
    trPSt.res_impurity = res_impurity;
    trPSt.gt_impurity = gt_impurity;
    trPSt.success_tracks = success_tracks ;
    
    //compute number of detections that are assigned to correct track (defined by matching results tracks to groundtruth tracks)
    int nsuccess_obj = 0;
    if(trPSt.count_error_objs)
    {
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
        
        //std::cout << "hungarian matching of " << nres << " result tracks to " << ngt << " groundtruth tracks \n";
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
        
        trPSt.success_objs = nsuccess_obj;
    }
    
    
    bool showoccstat = trPSt.showoccstat;
    bool showdetail = trPSt.showdetail;
    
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
    
    bool showidstat = false;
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
}