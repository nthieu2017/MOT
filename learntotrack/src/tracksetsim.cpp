#include "tracksetsim.h"
#include <random>
#include "trackvisualizer.h"
#include "siamesesim.h"
#include <QFileInfo>
#include <QDir>
#include <zlib.h>

extern std::default_random_engine generator;

struct SimulatedMotionParams
{
    int first_f, last_f;             //first and last frames
    float vx, vy;                    //velocity
    double ax=0, ay=0;                   //acceleration
    double t0;                       //reference time t=0
    float xc, yc;                    //reference position at t=0
                                     //the motion equation on plane is 
                                     // x_p(t) = xc + t*vx  + 0.5*t*t*ax
                                     // y_p(t) = yc + t*vy  + 0.5*t*t*ay
    
    cv::Mat H;                       //homography mapping                                     
                                     //so the final simulated image position is computed as:
                                     // [x_im(t) , y_im(t)] = H [x_p(t), y_p(t)]    
    
    int difficult_scene = 0;
    
    void obj_position(double tme, double &x, double& y)
    {
        double t = tme - t0;
        if(H.empty())
        {
            x = xc + t*vx  + 0.5*t*t*ax;
            y = yc + t*vy  + 0.5*t*t*ay;
        }
        else
        {
            homography(xc + t*vx, yc + t*vy, H, x, y);
        }
    }
    
    double curvature(double tme)
    {
        double t = tme - t0;
        if(H.empty())
        {
            //curvature = (y"x' - x"y')/(x'^2 + y'^2)^3/2
            double xt = vx + ax*t;
            double yt = vy + ay*t;
            double md = xt*xt + yt*yt;
            double curvt = (ay*xt - ax*yt)/(md*sqrt(md));
            return curvt;
        }
        else
        {
            return 0;
        }
    }
};

struct SimulSensorInfo
{
    cv::Mat H2w;                     //homography mapping from image to North-East-Down (x:North, y:East, z: Down)
    cv::Mat H2im;                    //homography from world to image
                                     
    double px,py,pz;                 //camera pointing direction in the NED reference system
    double FOV;                      //camera's FOV in degree
    double focal;
    double cam_alt;                  //camera's altitude
    
    float y_hrzn_left, y_hrzn_right; //the image y-coordinate of the two horizon end points
    float x_bot_min, x_bot_max;      //the range of x-coordinates of the portion of the horizon that is inside the image
    
    float v_ground_max;              //max ground velocity
    float a_ground_max;
    
    double range_to_sensor(float x_world, float y_world)
    {        
        return x_world*px + y_world*py + cam_alt*pz;
    }
    
    double y_hrzn(double x_im)
    {
        //return the image y-coodinate of the horizon point for the given x-coordinate
        return -(H2w.at<double>(2,0)*x_im + H2w.at<double>(2,2)) / H2w.at<double>(2,1);
    }
};

struct SimulSceneInfo
{
    bool use_sensor_info = false;
    bool ground_vehicle_scene;
    
    float v_dominant_x, v_dominant_y;
    float xc_dominant, yc_dominant;
    
    int difficult_scene = 0;
    
    SimulSensorInfo caminf;
    
    float x_bot_r, x_bot_l, x_bot_width;
};

void velocity_around_dominant(float v_dominant_x, float v_dominant_y, float vmax, double timestep, float&vx, float& vy)
{
    //generate a velocity vector in the dominant direction or opposite to it
    // -1 < v_dominant_x, v_dominant_y <= 1
    if(std::uniform_real_distribution<float>(0,1)(generator) < 0.6)
    {
        //select the direction
        vx = (1 + 0.1*std::uniform_real_distribution<float>(-1, 1)(generator))* v_dominant_x;
        vy = (1 + 0.1*std::uniform_real_distribution<float>(-1, 1)(generator))* v_dominant_y;
        float vnorm = sqrt(vx*vx + vy*vy);
        vx /= vnorm;
        vy /= vnorm;

        //select the length (negative for the opposite direction)
        float vlength = std::uniform_real_distribution<float>(-vmax, vmax)(generator);
        vx *= vlength/timestep;
        vy *= vlength/timestep;
    }
    else
    {
        //similar but just without normalization
        vx = (1 + 0.1*std::uniform_real_distribution<float>(-1, 1)(generator))* v_dominant_x;
        vy = (1 + 0.1*std::uniform_real_distribution<float>(-1, 1)(generator))* v_dominant_y;
        if(std::uniform_real_distribution<float>(0,1)(generator) < 0.4)
        {
            //select the opposite direction
            vx = -vx;
            vy = -vy;
        }

        vx *= vmax/timestep;
        vy *= vmax/timestep;
    }    
}

void simul_line_params(int k, float prev_tme, float prev_x, float prev_y, float prev_vx, float prev_vy, TrackSetOptions opt, SimulSceneInfo sceneinf,
                       SimulatedMotionParams& smot)
{
    int difficult_scene = 0;
    
    float vxmax = opt.normimsize*opt.tssp.vxmax/400;
    float vymax = opt.normimsize*opt.tssp.vymax/400;
    
    float axmax = opt.normimsize*opt.tssp.axmax/400;
    float aymax = opt.normimsize*opt.tssp.aymax/400;
    
    float& xc = smot.xc;
    float& yc = smot.yc;
    float& vx = smot.vx;
    float& vy = smot.vy;
    double& ax = smot.ax;
    double& ay = smot.ay;
    int& first_f = smot.first_f;
    int& last_f =smot.last_f;
    double& t0 = smot.t0;
    double timestep = opt.timestep;
    float v_dominant_x = sceneinf.v_dominant_x;
    float v_dominant_y = sceneinf.v_dominant_y;
    float xc_dominant = sceneinf.xc_dominant;
    float yc_dominant = sceneinf.yc_dominant;
    
    ax = 0; ay = 0;
    

    if(sceneinf.difficult_scene==1)
    {
        int prev_last_f = (int)(0.5 + prev_tme/timestep);
        //simulating a track that appears to continue a previous track but in either the opposite direction or a new random direction
        int next_f = prev_last_f + std::uniform_int_distribution<int>(1, opt.maxocclength)(generator);

        if(k >0 && next_f + opt.mintracklength < opt.max_track_length)
        {
            first_f = next_f;
            last_f = std::uniform_int_distribution<int>(first_f + opt.mintracklength, opt.max_track_length -1)(generator);
            t0 = 0.5*(first_f + last_f)*timestep;

            if(std::uniform_real_distribution<float>(0,1)(generator) < 0.2)
            {
                //this track moves in the opposite direction of the previous track
                vx = - prev_vx + 0.1*std::uniform_real_distribution<float>(-1, 1)(generator)*prev_vx;
                vy = - prev_vy + 0.1*std::uniform_real_distribution<float>(-1, 1)(generator)*prev_vy;
            }
            else
            {
                //this track just picks a different direction 
                vx = std::uniform_real_distribution<float>(-vxmax, vxmax)(generator)/timestep;
                vy = std::uniform_real_distribution<float>(-vymax, vymax)(generator)/timestep;
            }

            //the start position should lie on the predicted trajectory of the previous track
            //prev_x + (first_f*timestep - prev_tme)*prev_vx = x(first_f*timestep) = xc + (first_f*timestep - t0)*vx
            //
            float start_tme = first_f*timestep;
            xc = prev_x + (start_tme - prev_tme)*prev_vx - (start_tme - t0)*vx 
                + 0.0475*std::uniform_real_distribution<float>(-opt.normimsize, opt.normimsize)(generator);
            yc = prev_y + (start_tme - prev_tme)*prev_vy - (start_tme - t0)*vy 
                + 0.0475*std::uniform_real_distribution<float>(-opt.normimsize, opt.normimsize)(generator);
            
            difficult_scene = 1;

        }
    }
    else if(sceneinf.difficult_scene==2 && v_dominant_x!=0 && v_dominant_y!=0)
    {
        //simulating a track in a dominant strip (like a road)
        first_f = std::uniform_int_distribution<int>(0, opt.max_track_length - opt.mintracklength -1)(generator);       //first frame
        last_f = std::uniform_int_distribution<int>(first_f + opt.mintracklength, opt.max_track_length -1)(generator);

        t0 = 0.5*(first_f + last_f)*timestep;                            //reference time

        //generate a velocity vector in the dominant direction or opposite to it
        velocity_around_dominant(v_dominant_x, v_dominant_y, vxmax, timestep, vx, vy);            

        //generate the reference position (xc, yc) in a strip around the dominant line
        // we want to constrain (xc, yc) to be within (0,opt.normimsize) x (0,opt.normimsize1)
        //therefore:   xc = xc_dominant + t*v_dominant_x >=0  => t*v_dominant_x > -xc_dominant
        //             xc = xc_dominant + t*v_dominant_x <opt.normimsize  => t*v_dominant_x < opt.normimsize -xc_dominant
        float tmin_x = v_dominant_x > 0 ? - xc_dominant/v_dominant_x :  xc_dominant/v_dominant_x;
        float tmin_y = v_dominant_y > 0 ? -yc_dominant/v_dominant_y : yc_dominant/v_dominant_y;

        float tmin = tmin_x < tmin_y ? tmin_y : tmin_x;          //make sure tmin > both tmin_x and tmin_y

        float tmax_x = v_dominant_x > 0 ? (opt.normimsize - xc_dominant)/v_dominant_x : -(opt.normimsize - xc_dominant)/v_dominant_x;
        float tmax_y = v_dominant_y > 0 ? (opt.normimsize - yc_dominant)/v_dominant_y : -(opt.normimsize - yc_dominant)/v_dominant_y;

        float tmax = tmax_x < tmax_y ? tmax_x : tmax_y;          //make sure tmax < both tmax_x and tmax_y

        float t = std::uniform_real_distribution<float>(tmin, tmax)(generator);            

        xc = xc_dominant + t*v_dominant_x 
            + 0.073*std::uniform_real_distribution<float>(-opt.normimsize, opt.normimsize)(generator);     //add some a random deviation from the dominant line
        yc = yc_dominant + t*v_dominant_y 
            + 0.073*std::uniform_real_distribution<float>(-opt.normimsize, opt.normimsize)(generator);
        //xc = std::uniform_real_distribution<float>(0,opt.normimsize)(generator);     //reference position
        //yc = std::uniform_real_distribution<float>(0,opt.normimsize)(generator);
        difficult_scene = 2;
    }


    if(difficult_scene==0)
    {
        first_f = std::uniform_int_distribution<int>(0, opt.max_track_length - opt.mintracklength -1)(generator);       //first frame
        last_f = std::uniform_int_distribution<int>(first_f + opt.mintracklength, opt.max_track_length -1)(generator);

        xc = std::uniform_real_distribution<float>(0,opt.normimsize)(generator);     //reference position
        yc = std::uniform_real_distribution<float>(0,opt.normimsize)(generator);

        t0 = 0.5*(first_f + last_f)*timestep;                            //reference time

        vx = 0, vy = 0;
        if(opt.tssp.p_static==0 || std::uniform_real_distribution<float>(0,1)(generator) > opt.tssp.p_static)
        {
            vx = std::uniform_real_distribution<float>(-vxmax, vxmax)(generator)/timestep;
            vy = std::uniform_real_distribution<float>(-vymax, vymax)(generator)/timestep;
        }       
        
        if(opt.tssp.p_nonlinear>0)
        {
            if(std::uniform_real_distribution<float>(0,1)(generator) < opt.tssp.p_nonlinear)
            {
                double timestep2 = timestep*timestep;
                ax = std::uniform_real_distribution<float>(-axmax, axmax)(generator)/timestep2;
                ay = std::uniform_real_distribution<float>(-aymax, aymax)(generator)/timestep2;
            }
        }
    }
    
    smot.difficult_scene = difficult_scene;
}

static const double RAD_PER_DEGREE = CV_PI/180;

cv::Mat rotYdegree(double degr)
{
    cv::Mat R = cv::Mat::eye(3,3, CV_64F);
    double m_d = degr*RAD_PER_DEGREE;
    double cd = cos(m_d), sd =sin(m_d);
    R.at<double>(0,0) = cd;
    R.at<double>(2,2) = cd;
    R.at<double>(0,2) = -sd;
    R.at<double>(2,0) = sd;

    return R;
}

cv::Mat rotXdegree(double degr)
{
    cv::Mat R = cv::Mat::eye(3,3, CV_64F);
    double m_d = degr*RAD_PER_DEGREE;
    double cd = cos(m_d), sd =sin(m_d);
    R.at<double>(1,1) = cd;
    R.at<double>(2,2) = cd;
    R.at<double>(1,2) = sd;
    R.at<double>(2,1) = -sd;

    return R;
}


bool compute_sensor_data(TrackSetOptions opt, double sensor_elevation, double sensor_roll, double FOV, double alt2focal,
                       SimulSensorInfo& caminf)
{       
    cv::Mat R = rotYdegree(-sensor_elevation)*rotXdegree(-sensor_roll);;
    
    //transform from image to world (north-east-down)
    //target = R*(focal, x -ox, y - oy)   
    //intersecting with flat earth
    //target = target*cam_altitude/target(2)
    // tx = (R00*f + R01*(x - ox) + R02*(y - oy))*cam_alt/tz                //north
    // ty = (R10*f + R11*(x - ox) + R12*(y - oy))*cam_alt/tz                //east
    // tz = R20*f + R21*(x - ox) + R22*(y - oy)                             //down
    
    //std::cout << "R=" << R << std::endl;
    
    cv::Mat sensor_vec(3,1, CV_64F);
    sensor_vec.at<double>(0,0) = 1;
    sensor_vec.at<double>(1,0) = 0;
    sensor_vec.at<double>(2,0) = 0;
    sensor_vec = R*sensor_vec;
    caminf.px = sensor_vec.at<double>(0,0);
    caminf.py = sensor_vec.at<double>(1,0);
    caminf.pz = sensor_vec.at<double>(2,0);
    
    
    double ox = 0.5*opt.normimsize;             //principal point
    double oy = 0.5*opt.normimsize;    
    double focal = 0.5*opt.normimsize/tan(0.5*FOV*RAD_PER_DEGREE);         
    double cam_alt = alt2focal*focal;                 //camera altitude
    
    caminf.cam_alt = cam_alt;
    caminf.focal = focal;
    
    cv::Mat H2w(3, 3, CV_64F);
    
    H2w.at<double>(0,0) = cam_alt*R.at<double>(0,1);
    H2w.at<double>(0,1) = cam_alt*R.at<double>(0,2);
    H2w.at<double>(0,2) = cam_alt*(R.at<double>(0,0)*focal - R.at<double>(0,1)*ox - R.at<double>(0,2)*oy);
    
    H2w.at<double>(1,0) = cam_alt*R.at<double>(1,1);
    H2w.at<double>(1,1) = cam_alt*R.at<double>(1,2);
    H2w.at<double>(1,2) = cam_alt*(R.at<double>(1,0)*focal - R.at<double>(1,1)*ox - R.at<double>(1,2)*oy);
    
    H2w.at<double>(2,0) = R.at<double>(2,1);
    H2w.at<double>(2,1) = R.at<double>(2,2);
    H2w.at<double>(2,2) = R.at<double>(2,0)*focal - R.at<double>(2,1)*ox - R.at<double>(2,2)*oy;
    
    if(fabs(H2w.at<double>(2,2))>0.0001)
    {
        H2w /= H2w.at<double>(2,2);
    }
    //std::cout << "H2w=" << H2w << std::endl;
    
    caminf.H2w = H2w;
    caminf.H2im = H2w.inv();
    //std::cout << "H=" << smot.H << std::endl;
    if(fabs(caminf.H2im.at<double>(2,2))>0.0001)
    {
        caminf.H2im /= caminf.H2im.at<double>(2,2);
    }
    
    //horizon 
    float y_hrzn_left = -(H2w.at<double>(2,2)) / H2w.at<double>(2,1);
    float y_hrzn_right = -(H2w.at<double>(2,0)*opt.normimsize + H2w.at<double>(2,2)) / H2w.at<double>(2,1);
    
    if(y_hrzn_left >= opt.normimsize && y_hrzn_right >= opt.normimsize)
    {
        //horizon below the image bottom, camera pointing too high up
        //failed to simulate a reference point in the image space
        return false;
    }
    else 
    {
        float x_bot_min, x_bot_max;
        if(y_hrzn_left < opt.normimsize && y_hrzn_right < opt.normimsize)
        {
            x_bot_min = 0;
            x_bot_max = opt.normimsize;
        }
        else if(y_hrzn_left < opt.normimsize && y_hrzn_right >= opt.normimsize)
        {
            x_bot_min = 0;
            //(imsize - y_left)/(y_right - y_left) =  x_intercept / imsize
            x_bot_max = opt.normimsize*(opt.normimsize - y_hrzn_left) /(y_hrzn_right - y_hrzn_left);
        }
        else if(y_hrzn_left >= opt.normimsize && y_hrzn_right < opt.normimsize)
        {
            x_bot_min = opt.normimsize*(opt.normimsize - y_hrzn_left) /(y_hrzn_right - y_hrzn_left);
            x_bot_max = opt.normimsize;
        }
        
        if(x_bot_min > x_bot_max)
        {
            std::cout << "error in simul_sensor_data: " << x_bot_min << " " << x_bot_max << std::endl;
            exit(0);
        }
        
        caminf.y_hrzn_left = y_hrzn_left;
        caminf.y_hrzn_right = y_hrzn_right;
        caminf.x_bot_min = x_bot_min;
        caminf.x_bot_max = x_bot_max;
                
        //set the max ground speed
        float xc_im = 0.5*(x_bot_min + x_bot_max);
        float yc_im_min = -(H2w.at<double>(2,0)*xc_im + H2w.at<double>(2,2)) / H2w.at<double>(2,1);  
        if(yc_im_min<0) yc_im_min = 0;
        
        float yc_im_max = opt.normimsize;
        //determine the nearest point along the vertical x= xc_im
        double xx_min, yy_min, d_min;
        homography(xc_im, yc_im_max, H2w, xx_min, yy_min);
        d_min = sqrt(xx_min*xx_min + yy_min*yy_min + cam_alt*cam_alt);
        float step_y = opt.normimsize/400.0;
        if(yc_im_max - yc_im_min > 2*step_y)
        {
            for(float y = yc_im_max - step_y; y > yc_im_min; y -= step_y)
            {
                double xx, yy;
                homography(xc_im, y, H2w, xx, yy);
                double d = sqrt(xx*xx + yy*yy + cam_alt*cam_alt);
                if(d < d_min)
                {
                    d_min = d;
                }
            }
        }
        
        //set the max ground velocity at that nearest point
        caminf.v_ground_max = opt.normimsize*opt.tssp.vxmax/400*d_min/focal;
        caminf.a_ground_max = opt.normimsize*opt.tssp.axmax/400*d_min/focal;
        
        return true;
    }

}

bool simul_sensor_data(TrackSetOptions opt, SimulSensorInfo& caminf)
{    
    double sensor_elevation = std::uniform_real_distribution<float>(opt.tssp.sensor_elevation_min, opt.tssp.sensor_elevation_max)(generator);
    //sensor_elevation = -5;    
    double sensor_roll = std::uniform_real_distribution<float>(-opt.tssp.sensor_roll_max, opt.tssp.sensor_roll_max)(generator);    
    double FOV = std::uniform_real_distribution<float>(opt.tssp.FOV_min, opt.tssp.FOV_max)(generator);     
    
    return compute_sensor_data(opt, sensor_elevation, sensor_roll, FOV, opt.tssp.alt2focal, caminf);
}

bool simul_scene_data1(TrackSetOptions opt, SimulSceneInfo& sceneinf)
{
    sceneinf.use_sensor_info = std::uniform_real_distribution<float>(0, 1)(generator) < opt.tssp.p_use_sensor;
    
    SimulSensorInfo& caminf = sceneinf.caminf;
    
    if(sceneinf.use_sensor_info)
    {                
        bool rc = simul_sensor_data(opt, caminf);
        
        sceneinf.ground_vehicle_scene = std::uniform_real_distribution<float>(0, 1)(generator) < opt.tssp.p_ground_vehicle;
        
        if(sceneinf.ground_vehicle_scene)
        {
            sceneinf.v_dominant_x = 1;     //north
            sceneinf.v_dominant_y  = std::uniform_real_distribution<float>(-0.7, 0.7)(generator);  //east

            double x_bot_r, x_bot_l;

            if(sceneinf.v_dominant_y<0)
            {
                double hz_w_x, hz_w_y;
                double y_shz_r = caminf.y_hrzn_right + 5*opt.normimsize/400;
                homography(opt.normimsize, y_shz_r, caminf.H2w, hz_w_x, hz_w_y);
                double r = caminf.range_to_sensor(hz_w_x, hz_w_y);
                //std::cout << "r=" << r << std::endl;
                hz_w_x -= 0.95*sceneinf.v_dominant_x*r;
                hz_w_y -= 0.95*sceneinf.v_dominant_y*r;
                double xx, yy;
                homography(hz_w_x, hz_w_y, caminf.H2im, xx, yy);
                //std::cout << y_shz_r << " xx=" <<  xx << "   yy=" <<  yy << std::endl;
                if(yy < y_shz_r)
                {
                    //wrong side intersection
                    x_bot_r = 2*opt.normimsize;
                }
                else
                {
                    //(y - y_shz_r)/(x - opt.normimsize) = (yy - y_shz_r)/(xx - opt.normimsize)
                    x_bot_r = (opt.normimsize - y_shz_r)*(xx - opt.normimsize)/(yy - y_shz_r) + opt.normimsize;
                    if(x_bot_r > 2*opt.normimsize)
                    {
                        x_bot_r = 2*opt.normimsize;
                    }
                    if(x_bot_r < caminf.x_bot_max)
                    {
                        x_bot_r = caminf.x_bot_max;
                    }
                }
                x_bot_l = caminf.x_bot_min;
            }
            else
            {
                double hz_w_x, hz_w_y;
                double y_shz_l = caminf.y_hrzn_left + 5*opt.normimsize/400;
                homography(0, y_shz_l, caminf.H2w, hz_w_x, hz_w_y);
                double r = caminf.range_to_sensor(hz_w_x, hz_w_y);
                hz_w_x -= 0.95*sceneinf.v_dominant_x*r;
                hz_w_y -= 0.95*sceneinf.v_dominant_y*r;
                double xx, yy;
                homography(hz_w_x, hz_w_y, caminf.H2im, xx, yy);
                //std::cout << "y_shz_l=" << y_shz_l << " hz_w_x=" << hz_w_x <<  " hz_w_y=" << hz_w_y << " xx=" << xx << " yy=" << yy  << std::endl;
                if(yy < y_shz_l)
                {
                     x_bot_l = -2*opt.normimsize;
                }
                else
                {
                    //(y - y_shz_l)/x = (yy - y_shz_l)/xx
                    x_bot_l = (opt.normimsize - y_shz_l)*xx/(yy - y_shz_l);
                    if(x_bot_l < -2*opt.normimsize)
                    {
                        x_bot_l = -2*opt.normimsize;
                    }
                    if(x_bot_l > caminf.x_bot_min)
                    {
                        x_bot_l = caminf.x_bot_min;
                    }
                }
                x_bot_r = caminf.x_bot_max;
            }

            //std::cout << "x_bot_l=" <<  x_bot_l << "   x_bot_r=" <<  x_bot_r << std::endl;

            sceneinf.x_bot_r = x_bot_r;
            sceneinf.x_bot_l = x_bot_l;
            sceneinf.x_bot_width = std::uniform_real_distribution<float>(0.2*opt.normimsize, 3*opt.normimsize)(generator);
        }
        
        return rc;
    }
    else
    {
        if(std::uniform_real_distribution<float>(0,1)(generator) < opt.tssp.p_difficult)
        {
            float r = std::uniform_real_distribution<float>(0,1)(generator);
            sceneinf.difficult_scene = r < 0.6 ? 1 : 2;            
        }
        else
        {
            sceneinf.difficult_scene =  0;
        }          
        
        sceneinf.v_dominant_x = std::uniform_real_distribution<float>(-1, 1)(generator);
        sceneinf.v_dominant_y = std::uniform_real_distribution<float>(-1, 1)(generator);
        sceneinf.xc_dominant = std::uniform_real_distribution<float>(0,opt.normimsize)(generator);     //reference position
        sceneinf.yc_dominant = std::uniform_real_distribution<float>(0,opt.normimsize)(generator);                      
    }
    
    return true;
}

bool simul_scene_data(TrackSetOptions opt, SimulSceneInfo& sceneinf)
{
    for(int i=0; i<10; i++)
    {
        if(simul_scene_data1(opt, sceneinf))
        {
            return true;
        }
    }
    
    return false;
}

bool simul_planar_motion(TrackSetOptions opt, SimulSceneInfo sceneinf, SimulatedMotionParams& smot)
{  
    SimulSensorInfo& caminf = sceneinf.caminf;
    
    cv::Mat H2w = caminf.H2w;        
    smot.H = caminf.H2im;       
    
    //sample a ground point in the FOV
    float y_hrzn_left = caminf.y_hrzn_left;
    float y_hrzn_right = caminf.y_hrzn_right;
    float yc_im_max = opt.normimsize;
    
    if(y_hrzn_left >= yc_im_max && y_hrzn_right >= yc_im_max)
    {
        //horizon below the image bottom, camera pointing too high up
        //failed to simulate a reference point in the image space
        return false;
    }
    else 
    {          
        for(int tl=0; tl < 10; tl++)
        {
            smot.first_f = std::uniform_int_distribution<int>(0, opt.max_track_length - opt.mintracklength -1)(generator);       //first frame
            smot.last_f = std::uniform_int_distribution<int>(smot.first_f + opt.mintracklength, opt.max_track_length -1)(generator);
            smot.t0 = 0.5*(smot.first_f + smot.last_f)*opt.timestep;              
            float v_max = caminf.v_ground_max;    
            float a_max = caminf.a_ground_max;
            float vx = 0, vy = 0;
            float ax = 0, ay = 0;

            if(sceneinf.ground_vehicle_scene)
            {               
                float dw = 0.5*sceneinf.x_bot_width;
                float x_dominant = std::uniform_real_distribution<float>(sceneinf.x_bot_l + dw, sceneinf.x_bot_r - dw)(generator);

                //float xc_im = std::uniform_real_distribution<float>(caminf.x_bot_min, caminf.x_bot_max)(generator);
                float x_bot_im = std::uniform_real_distribution<float>(x_dominant - dw, x_dominant + dw)(generator);

                double dpw_x, dpw_y;
                homography(x_bot_im, opt.normimsize, H2w, dpw_x, dpw_y);
                dpw_x += sceneinf.v_dominant_x;
                dpw_y += sceneinf.v_dominant_y;
                double x2, y2;
                homography(dpw_x, dpw_y, caminf.H2im, x2, y2);

                double ddx = x2 - x_bot_im;          //dominant direction vector in image
                double ddy = y2 - yc_im_max;

                double hrzn_slope = (y_hrzn_right - y_hrzn_left)/opt.normimsize;
                //(y - opt.normimsize) *ddx =  (x - x_bot_im) *ddy;
                //(y - y_hrzn_left)/x = hrzn_slope;
                //(y - opt.normimsize) *ddx*hrzn_slope =  (y - y_hrzn_left - x_bot_im*hrzn_slope) *ddy;
                //y(ddx*hrzn_slope - ddy) = opt.normimsize *ddx*hrzn_slope - (y_hrzn_left + x_bot_im*hrzn_slope) *ddy

                float yc_im_min = (opt.normimsize *ddx*hrzn_slope - (y_hrzn_left + x_bot_im*hrzn_slope) *ddy) / (ddx*hrzn_slope - ddy);

                //std::cout << "ddx/ddy=" << ddx/ddy << std::endl;

                if(fabs(ddx/ddy) > 0.01)
                {
                    float yc_right = (opt.normimsize - x_bot_im) *ddy/ddx + opt.normimsize;
                    float yc_left = (- x_bot_im) *ddy/ddx + opt.normimsize;

                    float yc_edge_min, yc_edge_max;
                    if(yc_right > yc_left)
                    {
                        yc_edge_min = yc_left;
                        yc_edge_max = yc_right;
                    }
                    else
                    {
                        yc_edge_min = yc_right;
                        yc_edge_max = yc_left;
                    }

                    //std::cout << yc_im_min << ", " << yc_im_max << ", " << yc_edge_min << ", " << yc_edge_max << "\n";

                    if(yc_im_max > yc_edge_max)
                    {
                        yc_im_max = yc_edge_max;
                    }

                    if(yc_im_min < yc_edge_min)
                    {
                        yc_im_min = yc_edge_min;
                    }
                }

                if(yc_im_min <0)
                {
                    yc_im_min = 0;
                }
                float yc_im = std::uniform_real_distribution<float>(yc_im_min, yc_im_max)(generator);   
                float xc_im = (yc_im - opt.normimsize) *ddx /ddy + x_bot_im;

                //std::cout << "xc=" << xc_im << " yc=" << yc_im << "\n";

                //mapping to ground
                double xc_gr, yc_gr;
                homography(xc_im, yc_im, H2w, xc_gr, yc_gr);
                smot.xc = xc_gr;
                smot.yc = yc_gr;

                velocity_around_dominant(sceneinf.v_dominant_x, sceneinf.v_dominant_y, v_max, opt.timestep, vx, vy);
            }
            else
            {
                float xc_im = std::uniform_real_distribution<float>(caminf.x_bot_min, caminf.x_bot_max)(generator);
                float yc_im_min = caminf.y_hrzn(xc_im);         //y-position of the horizon
                if(yc_im_min <0)
                {
                    yc_im_min = 0;
                }
                float yc_im = std::uniform_real_distribution<float>(yc_im_min, yc_im_max)(generator);                

                //mapping to ground
                double xc_gr, yc_gr;
                homography(xc_im, yc_im, H2w, xc_gr, yc_gr);
                smot.xc = xc_gr;
                smot.yc = yc_gr;

                //simulate velocity                                                            
                if(opt.tssp.p_static==0 || std::uniform_real_distribution<float>(0,1)(generator) > opt.tssp.p_static)
                {
                    vx = std::uniform_real_distribution<float>(-v_max, v_max)(generator)/opt.timestep;
                    vy = std::uniform_real_distribution<float>(-v_max, v_max)(generator)/opt.timestep; 
                    //vx = -v_max;

                    //double timestep2 = opt.timestep*opt.timestep;
                    //ax = std::uniform_real_distribution<float>(-a_max, a_max)(generator)/timestep2;
                    //ay = std::uniform_real_distribution<float>(-a_max, a_max)(generator)/timestep2;
                }                   
            }

            smot.vx = vx;
            smot.vy = vy;
            //smot.ax = ax;
            //smot.ay = ay;            

            //remove world points that appear behind the sensor
            std::vector<int> fvec;
            for(int f = smot.first_f; f <= smot.last_f; f++)
            {            
                float tme = f*opt.timestep;                        
                double t = tme - smot.t0;
                double r = caminf.range_to_sensor(smot.xc + t*smot.vx, smot.yc + t*smot.vy);                            
                if(r>0)
                {
                    fvec.push_back(f);
                }
            }
            if(fvec.empty())
            {
                continue;
            }
            smot.first_f = fvec.front();
            smot.last_f = fvec.back();           
            
            break;
        }
    }
    
    return true;
}

void test_simul_planar_motion()
{
    TrackSetOptions opt;
    
    opt.tssp.p_use_sensor = 1;
    
    opt.normimsize = 4;
    opt.timestep = 0.1;
        
    double noise_std_x = opt.tssp.sx*opt.normimsize/400;
    double noise_std_y = opt.tssp.sy*opt.normimsize/400;
        
    SimulSceneInfo sceneinf;
    SimulatedMotionParams smot;    
    
    simul_scene_data(opt, sceneinf);
    std::cout << "use_sensor_info=" << sceneinf.use_sensor_info << std::endl;
    std::cout << "ground_vehicle_scene=" << sceneinf.ground_vehicle_scene << std::endl;
    
    SimulSensorInfo& caminf = sceneinf.caminf;
    
    cv::Mat imout = cv::Mat::zeros(400, 400, CV_8UC3);
    
    cv::Mat H2w = caminf.H2w;

    float step_x = opt.normimsize/400;
    for(float xc_im = 0; xc_im < opt.normimsize; xc_im += step_x)
    {
        float yc_im_max = opt.normimsize;
        float yc_im_min = 0;
        float yc_singular = caminf.y_hrzn(xc_im);

        cv::Point p = cv::Point(xc_im*400.0/opt.normimsize, yc_singular*400.0/opt.normimsize);   
        cv::circle(imout, p, 1, cv::Scalar(0,255,0), -1);
    }            
    
    for(int i=0; i<10; i++)
    {        
        simul_planar_motion(opt, sceneinf, smot);        

        int R,G,B;
        getcolorcode64(i, R, G, B);
        
        for(int f = smot.first_f; f <= smot.last_f; f++)
        {            
            float tme = f*opt.timestep;            
            double xx, yy;            
            smot.obj_position(tme, xx, yy);
            
            float x = xx + std::normal_distribution<float>(0, noise_std_x)(generator);
            float y = yy + std::normal_distribution<float>(0, noise_std_y)(generator);  
            cv::Point p = cv::Point(x*400.0/opt.normimsize, y*400.0/opt.normimsize); 
            cv::circle(imout, p, 5, cv::Scalar(R,G,B), 1);            
        }
    }
            
    cv::imwrite("horizn.png", imout);      
    
}


void simul_trackset(int nb, std::vector<std::vector<float>>& xb, 
                            std::vector<std::vector<float>>& yb, 
                            std::vector<std::string>& dnotes, 
                            TrackSetOptions opt)
{
    yb.clear();
    xb.clear();
    dnotes.clear();

    double timestep = opt.timestep;
    double noise_std_x = opt.tssp.sx*opt.normimsize/400;
    double noise_std_y = opt.tssp.sy*opt.normimsize/400;

    int nmax = opt.max_data_length;
    int nmax_reached = 0;

    for(int m=0; m<nb; m++)
    {
        std::vector<std::vector<float>> d_track;
        std::vector<std::vector<float>> lab_track;
        std::string scene_note = "Simulated";

        int ntrk = std::uniform_int_distribution<int>(1, opt.maxntracks)(generator);  //number of tracks to be generated
//        if(m==0)
//        {
//            std::cout << "ntrk=" << ntrk << std::endl;
//        }
        
        float prev_tme, prev_x, prev_y;
        float prev_vx, prev_vy;        
        
        //generate scene info
        SimulSceneInfo sceneinf;
        if(!simul_scene_data(opt, sceneinf))
        {
            std::cout << "failed simul_scene_data\n";
            exit(0);
        }
        
        if(sceneinf.use_sensor_info)
        {
            scene_note += " used sensor";
        }
        
        int k = 0;
        int nstops = 0;
        while(k < ntrk)
        {             
            SimulatedMotionParams smot;
            if(sceneinf.use_sensor_info)
            {
                simul_planar_motion(opt, sceneinf, smot); 
            }
            else
            {
                simul_line_params(k, prev_tme, prev_x, prev_y, prev_vx, prev_vy, opt, sceneinf, smot);
            }

            std::vector<std::vector<float>> d_t;
            std::vector<std::vector<float>> lab_t;

            int occ_count = 0;

            for(int f = smot.first_f; f <= smot.last_f; f++)
            {
                float tme = f*timestep;                
                double x, y; 
                smot.obj_position(tme, x, y);
                x += std::normal_distribution<float>(0, noise_std_x)(generator);
                y += std::normal_distribution<float>(0, noise_std_y)(generator);  
                                
                double curvt = smot.curvature(tme);
                if(fabs(curvt) > opt.tssp.curvt_max) break;                //stop if curvature is too high

                //simulating occlusions 
                if(occ_count < 0 && opt.p_occ > 0)
                {                                       
                    if(std::uniform_real_distribution<float>(0,1)(generator) < opt.p_occ)
                    {
                        occ_count = std::uniform_int_distribution<int>(1, opt.maxocclength)(generator);
                    }   
                }
                
                //simulating detection failure
                bool detect_fail = std::uniform_real_distribution<float>(0, 1)(generator) < opt.p_detect_fail;

                if(occ_count <= 0 && ! detect_fail)
                {
                    std::vector<float> vf(3);
                    vf[0] = tme;
                    vf[1] = x;
                    vf[2] = y;

                    std::vector<float> yf(YLABDIM);
                    yf[0] = k;
                    yf[1] = smot.vx;
                    yf[2] = smot.vy;
                    yf[3] = (smot.xc - smot.t0*smot.vx);
                    yf[4] = (smot.yc - smot.t0*smot.vy);
                    yf[5] = -2;

                    //if no occlusion
                    d_t.push_back(vf);
                    lab_t.push_back(yf);
                }
                occ_count--;
            }

            if(d_t.size() >= opt.mintracklength)
            {
                //if have enough points
                for(int i=0; i< d_t.size(); i++)
                {
                    if (d_track.size() < nmax)
                    {
                        d_track.push_back(d_t[i]);
                        lab_track.push_back(lab_t[i]);
                    }
                    else
                    {
                        break;
                    }
                }
                if(d_track.size() >= nmax)
                {
                    break;
                }                

                //save the velocity at the end as that may be needed for the next simulation
                std::vector<float> last_vf = d_t[d_t.size()-1];
                prev_tme = last_vf[0];
                prev_x = last_vf[1];
                prev_y = last_vf[2];
                                
                prev_vx = smot.vx + smot.ax*(prev_tme- smot.t0);
                prev_vy = smot.vy + smot.ay*(prev_tme- smot.t0);
                k++;
                
                nstops = 0;
            }
            else
            {
                if(nstops++ > 1000)
                {
                    std::cout << "failed to simulate a track " << sceneinf.use_sensor_info << " " << sceneinf.caminf.y_hrzn_left << " "
                        << sceneinf.caminf.y_hrzn_right << std::endl;
                    exit(0);
                }
            }
        }   

        if(d_track.size() >= nmax)
        {
            nmax_reached++;
        }

        //computes the index of the subsequent element in the track
        for(int i=0; i < lab_track.size()-1; i++)
        {
            if (lab_track[i+1][0] != lab_track[i][0] )
            {
                //end of track
                lab_track[i][5] = -1;
            }
            else
            {
                lab_track[i][5] = i+1;
            }
        }
        lab_track[lab_track.size()-1][5] = -1;

        //padding with -1
        while(d_track.size() < nmax)
        {
            std::vector<float> vf = {-1,-1,-1};
            d_track.push_back(vf);
            lab_track.push_back(std::vector<float>(YLABDIM,-1));
        }

        //shuffle
        std::vector<int> idxvec(nmax), idxvec_inv(nmax);
        for(int i=0; i<nmax; i++) idxvec[i] = i;
        if (opt.shuffle)
        {
            std::shuffle(idxvec.begin(), idxvec.end(), generator);

            for(int i=0; i<nmax; i++) idxvec_inv[idxvec[i]] = i;

            //re-computes the index of the subsequent element
            for(int i=0; i < lab_track.size()-1; i++)
            {
                if(lab_track[i][5]>=0)
                {
                    lab_track[i][5] = idxvec_inv[lab_track[i][5]];
                }
            }
        }

        std::vector<float> r_lab_track(YLABDIM*nmax);
        std::vector<float> d_vec(3*nmax);
        for(int i=0; i<nmax; i++)
        {
            for(int j=0; j<3; j++) d_vec[i*3 +j] = d_track[idxvec[i]][j];
            //r_lab_track[i] = lab_track[idxvec[i]];
            for(int j=0; j<YLABDIM; j++) r_lab_track[i*YLABDIM +j] = lab_track[idxvec[i]][j];
        }

        xb.push_back(d_vec);
        yb.push_back(r_lab_track);
        dnotes.push_back(scene_note);        
    }

    if(nmax_reached > 0)
    {
        std::cout << "max total length (" << opt.max_data_length << ") reached!\n";
    }
}

void simul_trackset(int nb, std::vector<std::vector<float>>& xb, 
                            std::vector<std::vector<float>>& yb,                             
                            TrackSetOptions opt)
{
    std::vector<std::string> dnotes;
    simul_trackset(nb, xb, yb, dnotes, opt);
}

void get_tracks_per_sequence(const std::vector<SequenceInfo>& _seqInfs, std::vector<std::vector<TTrack>>& tts, int mintracklength)
{
    tts.clear();
    tts.resize(_seqInfs.size());
    for(int q=0; q < _seqInfs.size(); q++)
    {
        for(auto &t : _seqInfs[q].track_from_id)
        {
            if(t.second.length() > mintracklength)
            {
                tts[q].push_back(t.second);
            }
        }
    }
}

void getcolorcode512(int _id, int &R, int &G, int &B)
{
    int id = (_id*31) % 512;
    //1=Red; 2=Green; 3=Yellow; 4: Blue
    if((id & 511)==0)
    {
        B = R = 128; G = 255;
    }
    else
    {
        R = (id & 7)*36;
        G = ((id>>3) & 7)*36;
        B = ((id>>6) & 7)*36;
    }
}

void getcolorcode2(int id, int &R, int &G, int &B)
{
    //1=Red; 2=Green; 3=Yellow; 4: Blue
    if((id % 2)==0)
    {
        B = R = G = 0;
    }
    else
    {
        B = R = G = 255;
    }
}


void get_appfeatures_for_simulation(TPosition p, TrackSetOptions& opt, int imwidth, int imheight, std::vector<float> & ft, std::map< std::string, cv::Mat>& imrepos)
{
    if(appFeatureType() == HISTVP1_STR)
    {
        VisFeaturePtr f = p.features()[appFeatureType()];
        //std::cout << "app:" << appFeatureType() << " dim=" << f->dfeatures.size() << std::endl;
        //for(int j=0; j < f->dfeatures.size(); j++) std::cout << f->dfeatures[j] << " "; std::cout << std::endl;
        //exit(0);
        ft.resize(f->dfeatures.size());
        for(int j=0; j < f->dfeatures.size(); j++) ft[j] = f->dfeatures[j];
    }
    else if(appFeatureType() == RAWIM64_STR)
    {
        VisFeaturePtr f = p.features()[RAWIM64_STR];
        ft.resize(f->ffeatures.size());
        for(int j=0; j < f->ffeatures.size(); j++) ft[j] = f->ffeatures[j];
    }
    else if(appFeatureType() == Online_RAW224x224_STR)
    {        
        //compute features online        
        if (imrepos.find(p.imfile()) == imrepos.end())
        {
            imrepos[p.imfile()] = cv::imread(p.imfile());
        }
                        
        compute_object_appfeature(imrepos[p.imfile()],  p, Online_RAW224x224_STR);
        VisFeaturePtr f = p.features()[Online_RAW224x224_STR];
        ft.resize(f->ffeatures.size());
        for(int j=0; j < f->ffeatures.size(); j++) ft[j] = f->ffeatures[j];
        //std::cout << p.imfile() << ", " << f->ffeatures.size() << std::endl;   
        
        //since online we don't modify p or store computed features (which eats memory)
        p.features().erase(Online_RAW224x224_STR);
    }
    else if(appFeatureType() == AVINT_STR)
    {
        VisFeaturePtr f = p.features()[AVINT_STR];
        ft.resize(1);
        ft[0] = f->dfeatures[0];
    }
    else if(appFeatureType() == AVRGB_STR || appFeatureType() == AVrgb_STR || appFeatureType() == MedRGB_STR || appFeatureType() == Medrgb_STR)
    {
        VisFeaturePtr f = p.features()[appFeatureType()];
        ft.resize(3);
        ft[0] = f->dfeatures[0];
        ft[1] = f->dfeatures[1];
        ft[2] = f->dfeatures[2];
    }
    else if(appFeatureType() == "SRGB1")
    {
        ft.resize(3);
        ft[0] = 2.55;
        ft[1] = 1.28;
        ft[2] = 2.00;
    }
    else if(appFeatureType() == "SRGB2")
    {
        int R,G,B;
        getcolorcode2(p.trackID(), R, G, B);
        ft.resize(3);
        ft[0] = 0.01*R;
        ft[1] = 0.01*G;
        ft[2] = 0.01*B;
    }
    else if(appFeatureType() == "SRGB8")
    {
        int R,G,B;
        getcolorcode(p.trackID(), R, G, B);
        ft.resize(3);
        ft[0] = 0.01*R;
        ft[1] = 0.01*G;
        ft[2] = 0.01*B;
    }
    else if(appFeatureType() == "SRGB64")
    {
        int R,G,B;
        getcolorcode64(p.trackID(), R, G, B);
        ft.resize(3);
        ft[0] = 0.01*R;
        ft[1] = 0.01*G;
        ft[2] = 0.01*B;
    }
    else if(appFeatureType() == "SRGB512")
    {
        int R,G,B;
        getcolorcode512(p.trackID(), R, G, B);
        ft.resize(3);
        ft[0] = 0.01*R;
        ft[1] = 0.01*G;
        ft[2] = 0.01*B;
    }
    else if(is_Siamese(appFeatureType()))
    {
        std::shared_ptr<SiameseFeature> pf = std::static_pointer_cast<SiameseFeature>(p.features()[appFeatureType()]);

        ft.clear();
        if(!pf->sf.empty())
        {
            for(int i=0; i< pf->sf[0].size(); i++)
            {
                ft.push_back(pf->sf[0][i]);
            }
        }
    }    
    else
    {
        std::cout << "unknown appearance feature type\n";
        exit(0);
    }
    
    if(opt.use_size)
    {
        float wf = (p.xmax() - p.xmin()) / (double) imwidth;
        float hf = (p.ymax() - p.ymin()) / (double) imheight;
        float aspf = hf / (0.001 + wf);
        ft.push_back(wf);
        ft.push_back(hf);
        ft.push_back(aspf);
    }
}

void simulapp_trackset(int nb, const std::vector<SequenceInfo> seqInfs, 
                       std::vector<std::vector<float>>& xb, std::vector<std::vector<float>>& yb, std::vector<std::string>& dnotes, 
                       TrackSetOptions opt)
{
    yb.clear();
    xb.clear();
    dnotes.clear();

    double timestep = opt.timestep;
    double noise_std_x = opt.tssp.sx*opt.normimsize/400;
    double noise_std_y = opt.tssp.sy*opt.normimsize/400;

    int nmax = opt.max_data_length;
    int nmax_reached = 0;
    
    std::vector<std::vector<TTrack>> tts;
    
    //select tracks that exceed the minimum length
    get_tracks_per_sequence(seqInfs, tts, opt.mintracklength);

    //determine the max possible number of tracks per scene
    int maxntracks = 0;

    for(int q=0; q < tts.size(); q++)
    {
        if( maxntracks < tts[q].size())
        {
            maxntracks = tts[q].size();
        }
    }

    if(opt.maxntracks < maxntracks)
    {
        maxntracks = opt.maxntracks;
    }

    //std::cout << "max number of tracks:" << maxntracks << std::endl;

    //simulation
    for(int m=0; m<nb; m++)
    {
        std::vector<std::vector<float>> d_track;
        std::vector<std::vector<float>> lab_track;
        std::string scene_note = "SimulatedApp";

        int ntrk = std::uniform_int_distribution<int>(1, maxntracks)(generator);  //number of tracks to be generated

        std::vector<std::vector<std::vector<float>>> pos_data(ntrk);        
        std::vector<std::vector<float>> v_data(ntrk);
        std::vector<std::vector<std::vector<float>>> app_data(ntrk);

        float prev_tme, prev_x, prev_y;
        float prev_vx, prev_vy;        
        
        //generate scene info
        SimulSceneInfo sceneinf;
        simul_scene_data(opt, sceneinf);    

        int k = 0;
        while(k < ntrk)
        {
            SimulatedMotionParams smot;
            if(sceneinf.use_sensor_info)
            {
                simul_planar_motion(opt, sceneinf, smot); 
            }
            else
            {
                simul_line_params(k, prev_tme, prev_x, prev_y, prev_vx, prev_vy, opt, sceneinf, smot);
            }

            std::vector<std::vector<float>> d_t;

            int occ_count = 0;

            for(int f = smot.first_f; f <= smot.last_f; f++)
            {
                float tme = f*timestep;                           
                double x, y; 
                smot.obj_position(tme, x, y);
                x += std::normal_distribution<float>(0, noise_std_x)(generator);
                y += std::normal_distribution<float>(0, noise_std_y)(generator);  
                                
                double curvt = smot.curvature(tme);
                if(fabs(curvt) > opt.tssp.curvt_max) break;                //stop if curvature is too high

                std::vector<float> vf;
                vf.push_back(tme);
                
                if(opt.use_motion)
                {
                    vf.push_back(x);
                    vf.push_back(y);
                }

                if(occ_count < 0 && opt.p_occ > 0)
                {
                    //simulating occlusions                    
                    if(std::uniform_real_distribution<float>(0,1)(generator) < opt.p_occ)
                    {
                        occ_count = std::uniform_int_distribution<int>(1, opt.maxocclength)(generator);
                    }   
                }
                
                //simulating detection failure
                bool detect_fail = std::uniform_real_distribution<float>(0, 1)(generator) < opt.p_detect_fail;

                if(occ_count <= 0 && ! detect_fail)
                {
                    //if no occlusion
                    d_t.push_back(vf);
                }
                occ_count--;
            }

            if(d_t.size() >= opt.mintracklength)
            {
                for(auto & vf : d_t)
                {
                    pos_data[k].push_back(vf);
                }

                v_data[k].push_back(smot.vx);
                v_data[k].push_back(smot.vy);
                v_data[k].push_back(smot.xc - smot.t0*smot.vx);
                v_data[k].push_back(smot.yc - smot.t0*smot.vy);

                std::vector<float> last_vf = d_t[d_t.size()-1];
                prev_tme = last_vf[0];
                prev_x = last_vf[1];
                prev_y = last_vf[2];

                prev_vx = smot.vx + smot.ax*(prev_tme- smot.t0);
                prev_vy = smot.vy + smot.ay*(prev_tme- smot.t0);
                k++;
            }
        }

        //generate appearance features

        int seqid;
        std::vector<int> tids;

        if(!opt.tssp.app_duplicate)
        {
            //search for sequences that have enough number of tracks > ntrk
            std::vector<int> seqidxs;
            std::vector<double> seq_weights;
            for(int q=0; q < seqInfs.size(); q++)
            {
                if(tts[q].size() >= ntrk)
                {
                    seqidxs.push_back(q);
                    seq_weights.push_back(seqInfs[q].sampling_weight);
                }
            }

            //random select sequence
            seqid = seqidxs[std::discrete_distribution<int>(seq_weights.begin(), seq_weights.end())(generator)];
            //shuffle the track indexes in video seqid
            for(int i = 0; i< tts[seqid].size(); i++)
            {
                tids.push_back(i);
            }
            std::shuffle(tids.begin(), tids.end(), generator);
        }
        else
        {
            std::vector<double> seq_weights;
            for(int q=0; q < seqInfs.size(); q++)
            {
                seq_weights.push_back(seqInfs[q].sampling_weight);
            }
            seqid = std::discrete_distribution<int>(seq_weights.begin(), seq_weights.end())(generator);

            int ti1 = std::uniform_int_distribution<int>(0, tts[seqid].size()-1)(generator);
            int ti2 = std::uniform_int_distribution<int>(0, tts[seqid].size()-1)(generator);
            int ti3 = std::uniform_int_distribution<int>(0, tts[seqid].size()-1)(generator);
            for(int i = 0; i < ntrk; i++)
            {
                //duplicate appearance (from only three real targets)
                tids.push_back(ti1);
                tids.push_back(ti2);
                tids.push_back(ti3);
            }

//            while(tids.size() < 3*ntrk || tids.size() < 3*tts[seqid].size())
//            {
//                //repeat the track ids so same id may be selected multiple times
//                for(int i = 0; i< tts[seqid].size(); i++)
//                {
//                    tids.push_back(i);
//                }
//            }
            std::shuffle(tids.begin(), tids.end(), generator);
        }

        std::map< std::string, cv::Mat> imrepos;            //use a temporary image repository if needed

        for(int k = 0; k < ntrk; k++)
        {
            const int nk = pos_data[k].size();            //k-th track's length

            app_data[k].resize(nk);
            TTrack t = tts[seqid][tids[k]];
            
            int imwidth = seqInfs[seqid].imwidth;
            int imheight = seqInfs[seqid].imheight;

            //std::cout << "simul len=" << nk <<" seq=" << seqid << " track" << t.ID() << " len=" << appf.size() << std::endl;

            if(nk <= t.length())
            {
                //simulated track is shorter than the real track
                //assign app features from a randomly selected segment of the track
                int f_start = std::uniform_int_distribution<int>(0, t.length() - nk)(generator);
                TTrack::PositionItr pt = t.begin();
                for(int i=0; i< f_start; i++)
                {
                    pt++;
                }
                for(int i=0; i< nk; i++, pt++)
                {                                        
                    //appearance features
                    get_appfeatures_for_simulation(*pt, opt, imwidth, imheight, app_data[k][i], imrepos);
                }
            }
            else
            {
                //simulated track is longer than the real track
                std::vector<std::vector<float>> appf(t.length());
                TTrack::PositionItr pt = t.begin();
                for(int i=0; pt != t.end(); pt++, i++)
                {
                    get_appfeatures_for_simulation(*pt, opt, imwidth, imheight, appf[i], imrepos);
                    //for(int j=0; j < ft.size(); j++) std::cout << ft[j] << " "; std::cout << std::endl;
                    //exit(0);
                }

                //interpolate appf into app_data[k]
                int prev = -1;
                for(int i=0; i< nk; i++)
                {
                    float fi = ((float)i * (appf.size() - 1.0))/(float)nk;      //fi always < appf.size() - 1
                    int idx = (int) fi;                 //integer time stamp
                    if(idx == prev)
                    {
                        //integer time stamp is the same as the previous one
                        //then do interpolation betweem idx and idx +1
                        app_data[k][i].resize(appf[idx].size());
                        for (int j=0; j< appf[idx].size(); j++)
                        {
                            app_data[k][i][j] = (fi - idx)*appf[idx][j] + (idx + 1 - fi)*appf[idx+1][j];
                        }
                    }
                    else
                    {
                        //a new integer time stamp, then use the original data
                        app_data[k][i] = appf[idx];
                        prev = idx;
                    }
                }
            }
        }

        //merge motion and appearance features
        for(int k = 0; k < ntrk; k++)
        {
            std::vector<float> yf(YLABDIM);
            yf[0] = k;
            yf[1] = v_data[k][0];
            yf[2] = v_data[k][1];
            yf[3] = v_data[k][2];
            yf[4] = v_data[k][3];
            yf[5] = -2;

            for(int i=0; i< pos_data[k].size(); i++)
            {
                std::vector<float> vf = pos_data[k][i];             //motion
                for(int j=0; j < app_data[k][i].size(); j++)
                {
                    vf.push_back(app_data[k][i][j]);                //appearance                    
                }                

                if (d_track.size() < nmax)
                {
                    d_track.push_back(vf);
                    lab_track.push_back(yf);
                }
                else
                {
                    break;
                }
            }
        }

        const int fdim = d_track[0].size();

        if(d_track.size() >= nmax)
        {
            nmax_reached++;
        }

        //computes the index of the subsequent element in the track
        for(int i=0; i < lab_track.size()-1; i++)
        {
            if (lab_track[i+1][0] != lab_track[i][0] )
            {
                //end of track
                lab_track[i][5] = -1;
            }
            else
            {
                lab_track[i][5] = i+1;
            }
        }
        lab_track[lab_track.size()-1][5] = -1;

        //padding with -1
        while(d_track.size() < nmax)
        {
            std::vector<float> vf(fdim, -1);
            d_track.push_back(vf);
            lab_track.push_back(std::vector<float>(YLABDIM,-1));
        }

        //shuffle
        std::vector<int> idxvec(nmax);
        for(int i=0; i<nmax; i++) idxvec[i] = i;        
        if (opt.shuffle)
        {
            std::shuffle(idxvec.begin(), idxvec.end(), generator);

            //re-computes the index of the subsequent element
            for(int i=0; i < lab_track.size()-1; i++)
            {
                if(lab_track[i][5]>=0)
                {
                    lab_track[i][5] = idxvec[lab_track[i][5]];
                }
            }
        }

        std::vector<float> r_lab_track(YLABDIM*nmax);
        std::vector<float> d_vec(fdim*nmax);
        for(int i=0; i<nmax; i++)
        {
            for(int j=0; j<fdim; j++) d_vec[i*fdim +j] = d_track[idxvec[i]][j];
            //r_lab_track[i] = lab_track[idxvec[i]];
            for(int j=0; j<YLABDIM; j++) r_lab_track[i*YLABDIM +j] = lab_track[idxvec[i]][j];
        }

        xb.push_back(d_vec);
        yb.push_back(r_lab_track);
        dnotes.push_back(scene_note);
    }

    if(nmax_reached > 0)
    {
        std::cout << "max total length (" << opt.max_data_length << ") reached!\n";
    }
}

void simulapp_trackset(int nb, const std::vector<SequenceInfo> seqInfs, 
                       std::vector<std::vector<float>>& xb, std::vector<std::vector<float>>& yb, 
                       TrackSetOptions opt)
{
    std::vector<std::string> dnotes;
    simulapp_trackset(nb, seqInfs, xb, yb, dnotes, opt);
}

bool sample_part_of_vid(const SequenceInfo& seqInf, int frme, TrackSetOptions opt,
                        std::vector<float>& d_vec, std::vector<float>& r_lab_track, std::string& scene_note,
                       int& nmax_reached, int& nwinsize_reduction)
{   
    std::vector<std::vector<float>> d_track;
    std::vector<std::vector<float>> lab_track;
        
    scene_note = seqInf.frameinfo[frme].imfile;
    
    double timestep = opt.timestep;
    double noise_dx = opt.smpl.dx*seqInf.imwidth/400;
    double noise_dy = opt.smpl.dy*seqInf.imheight/400;
    
    bool ignore_max_seqlen = opt.ignore_max_data_length;
    
    bool flip_x = false, flip_y = false;

    if(opt.smpl.flipboxes)
    {
        flip_x = std::uniform_int_distribution<int>(0,1)(generator)==0;
        flip_y = std::uniform_int_distribution<int>(0,1)(generator)==0;
    }

    float Tx=0, Ty = 0;
    if(opt.smpl.shiftboxes)
    {
        Tx = 0.1*std::uniform_real_distribution<float>(-opt.normimsize, opt.normimsize)(generator);
        Ty = 0.1*std::uniform_real_distribution<float>(-opt.normimsize, opt.normimsize)(generator);
    }

    float p_occ = seqInf.p_occ >=0 ? seqInf.p_occ : opt.p_occ;
    float p_detect_fail = seqInf.p_detect_fail >=0 ? seqInf.p_detect_fail : opt.p_detect_fail;
    
    //std::cout << "flip_x:" << flip_x << " flip_y:" << flip_y << std::endl;
    
    int x0 = 0, y0 = 0;
    int w = seqInf.imwidth;
    int h = seqInf.imheight;
    
    std::map< std::string, cv::Mat> imrepos;            //use a temporary image repository for generating appearance features, if needed

    std::map<int, TTrack> trks;                   //compile a list of tracks detected in this time period
    int winsize_reduced = 0;     
    
    while(1)
    {
        bool maxntrack_reached = false;
        trks.clear();
        std::map<int, int> occ_counts;
        int point_cnt = 0;
        cv::Mat current_motparams;
        for(int f= 0; f < opt.max_track_length; f++)
        {
            if(seqInf.movingcamera)
            {
                //compensate camera motion in case of a moving camera
                //this warps all collected detections in trks into the reference of the last frame                
                std::vector<TTrack> tk_vec;
                for(auto& tp: trks)
                {
                    tk_vec.push_back(tp.second);
                }

                //although the command explicitly changes only tk_vec, it in fact modifies all positions in trks since the positions are copied by their reference
                //note: only position data is modified, no appearance change
                track_motion_compensate(seqInf.frameinfo[f + frme].motparams, seqInf.frameinfo[f + frme].model_reset, current_motparams, tk_vec);
            }

            float tme = f*timestep;
            //gather all detections at this frame
            for(auto &trpnt : seqInf.frameinfo[f + frme].tps)
            {
                TPosition pos = trpnt.ptr->clone();
                
                //inject noise
                if (noise_dx>0)
                {
                    float xmin = pos.xmin() + std::uniform_real_distribution<float>(-noise_dx, noise_dx)(generator);
                    float xmax = pos.xmax() + std::uniform_real_distribution<float>(-noise_dx, noise_dx)(generator);
                    if (xmax > xmin + 1 && xmin>=0 && xmax < seqInf.imwidth-1)
                    {
                        pos.xmin() = xmin;
                        pos.xmax() = xmax;
                    }
                }
                
                if (noise_dy>0)
                {
                    float ymin = pos.ymin() + std::uniform_real_distribution<float>(-noise_dy, noise_dy)(generator);
                    float ymax = pos.ymax() + std::uniform_real_distribution<float>(-noise_dy, noise_dy)(generator);
                    if (ymax > ymin + 1 && ymin>=0 && ymax < seqInf.imheight-1)
                    {
                        pos.ymin() = ymin;
                        pos.ymax() = ymax;
                    }
                }

                float xc = 0.5*(pos.xmin() + pos.xmax());
                float yc = 0.5*(pos.ymin() + pos.ymax());

                //select only detections inside the given window
                if(xc >= x0 && xc < x0 + w && yc >= y0 && yc < y0 + h)
                {
                    pos.time() = tme;
                    int trck_id = pos.trackID();

                    if(trks.find(trck_id) == trks.end())
                    {
                        TTrack t;
                        t.dt->ID = trck_id;
                        trks[trck_id] = t;
                        occ_counts[trck_id] = 0;
                    }

                    if(occ_counts[trck_id] < 0 && p_occ > 0)
                    {
                        //simulating occlusions
                        if(std::uniform_real_distribution<float>(0,1)(generator) < p_occ)
                        {
                            occ_counts[trck_id]  = std::uniform_int_distribution<int>(1, opt.maxocclength)(generator);
                        }
                    }                                                

                    //simulating detection failure
                    bool detect_fail = std::uniform_real_distribution<float>(0, 1)(generator) < p_detect_fail;

                    if(occ_counts[trck_id]<=0 && ! detect_fail)
                    {
                        //no occlusion
                        trks[trck_id].addposition(pos);
                        point_cnt++;

                        if (!ignore_max_seqlen && trks.size() > opt.maxntracks && point_cnt > opt.max_data_length)
                        {
                            //reduce window size when both the number of trackes AND the number of points exceed the limits
                            w = 2*w/3;
                            h = 2*h/3;
                            //std::cout <<"reduce the window size by 1/3: w=" << w << " h=" << h << " \n";

                            x0 = std::uniform_int_distribution<int>(0, seqInf.imwidth - w)(generator);
                            y0 = std::uniform_int_distribution<int>(0, seqInf.imheight - h)(generator);

                            maxntrack_reached = true;
                            winsize_reduced++;
                        }                        

                    }
                }

                if(maxntrack_reached) break;
            }
            if(maxntrack_reached) break;

            //decrease occlusion counts for all tracks
            for(auto& oc: occ_counts)
            {
                oc.second--;
            }
        }

        //accept the track set only if the total number of points did not exceed opt.max_data_length
        if(!maxntrack_reached) break;
    }

    //std::cout << trks.size() << " tracks found\n";

    for(auto& tp: trks)
    {
        if(tp.second.length() >= opt.mintracklength)
        {
            //not accept too short tracks
            for(TTrack::PositionItr tpr = tp.second.begin(); tpr != tp.second.end(); tpr++)
            {
                float xc = 0.5*(tpr->xmin() + tpr->xmax())*opt.normimsize/seqInf.imwidth;          //normalize to normimsize x normimsize
                float yc = 0.5*(tpr->ymin() + tpr->ymax())*opt.normimsize/seqInf.imheight;

                if(flip_x)
                {
                    xc = opt.normimsize - xc;
                }

                if(flip_y)
                {
                    yc = opt.normimsize - yc;
                }

                if(opt.smpl.shiftboxes)
                {
                    xc += Tx;
                    yc += Ty;
                }

                std::vector<float> vf;
                vf.push_back(tpr->time());
                
                if(opt.use_motion)
                {
                    vf.push_back(xc);
                    vf.push_back(yc);
                }

                //add appearance features
                if(opt.use_appearance)
                {                    
                    std::vector<float> aft;
                    get_appfeatures_for_simulation(*tpr, opt, seqInf.imwidth, seqInf.imheight, aft, imrepos);
                    for(auto &f : aft)
                    {
                        vf.push_back(f);
                    }
                }

                std::vector<float> yf(YLABDIM);
                yf[0] = tpr->trackID();
                yf[1] = 0;
                yf[2] = 0;
                yf[3] = 0;
                yf[4] = 0;
                yf[5] = -2;

                if (d_track.size() < opt.max_data_length)
                {                    
                    d_track.push_back(vf);
                    lab_track.push_back(yf);
                }
                else
                {
                    break;
                }
            }
        }
    }

    //std::cout << d_track.size() << " data points\n";

    if(!ignore_max_seqlen && d_track.size() >= opt.max_data_length)
    {
        //std::cout << "nmax_reached: " << trks.size() << " tracks, maxlen:" << opt.max_track_length << " seq:" << sq << "\n";
        //std::cout <<"frme=" << frme << ":";
        //for(auto& tp: trks)
        //{
        //    std::cout << " " << tp.first;
        //}
        //std::cout << std::endl;

        nmax_reached++;
    }

    //if no track found, return
    if(d_track.empty())
    {
        return false;
    }
    
    //std::cout << d_track.size() << " data points sampled\n";

    if(winsize_reduced>0)
    {
        //std::cout << "winsize reduced: w=" << w << " h=" << h << " n=" << winsize_reduced << " seq:" << sq << std::endl;
        nwinsize_reduction++;
    }

    const int fdim = d_track[0].size();
    //std::cout << "fdim" << fdim << std::endl;

    //computes the index of the subsequent element in the track
    for(int i=0; i < lab_track.size()-1; i++)
    {
        if (lab_track[i+1][0] != lab_track[i][0] )
        {
            //end of track
            lab_track[i][5] = -1;
        }
        else
        {
            lab_track[i][5] = i+1;
        }
    }
    lab_track[lab_track.size()-1][5] = -1;

    //padding with -1
    while(!ignore_max_seqlen && d_track.size() < opt.max_data_length)
    {
        std::vector<float> vf(fdim, -1);
        d_track.push_back(vf);
        lab_track.push_back(std::vector<float>(YLABDIM,-1));
    }
    
    int seq_len = d_track.size();    

    //shuffle
    std::vector<int> idxvec(seq_len), idxvec_inv(seq_len);
    for(int i=0; i<seq_len; i++) idxvec[i] = i;
    
    if (opt.shuffle)
    {
        std::shuffle(idxvec.begin(), idxvec.end(), generator);

        for(int i=0; i<seq_len; i++) idxvec_inv[idxvec[i]] = i;

        //re-computes the index of the subsequent element
        for(int i=0; i < lab_track.size()-1; i++)
        {
            if(lab_track[i][5]>=0)
            {
                lab_track[i][5] = idxvec_inv[lab_track[i][5]];
            }
        }
    }

    r_lab_track.resize(YLABDIM*seq_len);
    d_vec.resize(fdim*seq_len);
    for(int i=0; i<seq_len; i++)
    {
        for(int j=0; j<fdim; j++) d_vec[i*fdim +j] = d_track[idxvec[i]][j];
        //r_lab_track[i] = lab_track[idxvec[i]];
        for(int j=0; j<YLABDIM; j++) r_lab_track[i*YLABDIM +j] = lab_track[idxvec[i]][j];
    }
    
    return true;
}

bool sample_part_of_vid(const SequenceInfo& seqInf, int frme, TrackSetOptions opt,
                        std::vector<float>& d_vec, std::vector<float>& r_lab_track, 
                       int& nmax_reached, int& nwinsize_reduction)
{
    std::string scene_note;
    return sample_part_of_vid(seqInf, frme, opt, d_vec, r_lab_track, scene_note, nmax_reached, nwinsize_reduction);
}

void get_activeframes_count(std::vector<SequenceInfo>& seqInfs, std::vector<double>& activeframes_count, 
                            std::vector<std::vector<float>>& activeframes_flags, TrackSetOptions opt)
{
    //determine sampling weights per sequence and frame
    activeframes_count.resize(seqInfs.size());
    activeframes_flags.resize(seqInfs.size());
    for(int q=0; q< seqInfs.size(); q++)
    {
        double sact = 0;

        if(seqInfs[q].frameinfo.size() > opt.max_track_length)
        {
            int L = seqInfs[q].frameinfo.size() - opt.max_track_length;
            activeframes_flags[q].resize(L);
            int s = 0;
            for(int i=0; i < opt.max_track_length; i++)
            {
                if(!seqInfs[q].frameinfo[i].tps.empty())
                {
                    s++;
                }
            }

            activeframes_flags[q][0] = s/(float) opt.max_track_length;                //average amount of active frames over max_track_length frames
            sact = activeframes_flags[q][0];

            for(int f=1; f < L; f++)
            {
                if(!seqInfs[q].frameinfo[f - 1].tps.empty())
                {
                    s--;
                }

                if(!seqInfs[q].frameinfo[f + opt.max_track_length - 1].tps.empty())
                {
                    s++;
                }

                activeframes_flags[q][f] = s/(float) opt.max_track_length;

                sact += activeframes_flags[q][f];
            }
        }
        activeframes_count[q] = sact;
        activeframes_count[q] *=  seqInfs[q].sampling_weight;
    }
}

void sample_trackset_from_vids(int nb, std::vector<SequenceInfo>& seqInfs, 
                               const std::vector<double>& activeframes_count,
                               const std::vector<std::vector<float>>& activeframes_flags,
                               std::vector<std::vector<float>>& xb, std::vector<std::vector<float>>& yb, std::vector<std::string>& dnotes,
                               TrackSetOptions opt)
{
    //sampling
    yb.clear();
    xb.clear();  
    dnotes.clear();
    
    int nmax_reached = 0;
    int nwinsize_reduction = 0;
    
    for(int m=0; m<nb; )
    {        
        //select a sequence
        //int sq = std::uniform_int_distribution<int>(0, seqInfs.size() -1)(generator);
        int sq = std::discrete_distribution<int>(activeframes_count.begin(), activeframes_count.end())(generator);

        const SequenceInfo& seqInf = seqInfs[sq];        
                           

        //int frme = std::uniform_int_distribution<int>(0, seqInf.frameinfo.size() - opt.max_track_length -1)(generator);
        int frme = std::discrete_distribution<int>(activeframes_flags[sq].begin(), activeframes_flags[sq].end())(generator);
        //std::cout << "m=" << m << " sq=" << sq << " p=" << activeframes_count[sq] << " frme=" << frme << std::endl;
        
        std::vector<float> d_vec, r_lab_track;
        std::string scene_note;
        if(sample_part_of_vid(seqInf, frme, opt, d_vec, r_lab_track, scene_note, nmax_reached, nwinsize_reduction))
        {
            xb.push_back(d_vec);
            yb.push_back(r_lab_track);
            dnotes.push_back(scene_note);

            m++;
        }
    }

    if(nmax_reached > 0)
    {
        std::cout << "max total length (" << opt.max_data_length << ") reached " << nmax_reached << " times!\n";
    }

    if(nwinsize_reduction > 0)
    {
        std::cout << "window size reduced " << nwinsize_reduction << " times\n";
    }
}

void sample_trackset_from_vids(int nb, std::vector<SequenceInfo>& seqInfs, 
                               std::vector<std::vector<float>>& xb, std::vector<std::vector<float>>& yb, std::vector<std::string>& dnotes,
                               TrackSetOptions opt)
{    
    //determine sampling weights per sequence and frame
    std::vector<double> activeframes_count;
    std::vector<std::vector<float>> activeframes_flags;
    get_activeframes_count(seqInfs, activeframes_count, activeframes_flags, opt);    

    //sampling
    sample_trackset_from_vids(nb, seqInfs, activeframes_count, activeframes_flags, xb, yb, dnotes, opt);
}

bool trackset2bin(std::vector<float>& xb, std::vector<float>& yb, std::string filepath)
{
    gzFile fp = gzopen(filepath.c_str(),"wb");
    
    size_t xnumelem = xb.size();
    gzwrite(fp, (void*) (&xnumelem), sizeof(xnumelem));    
    gzwrite(fp, (void*) (&xb[0]), xnumelem * sizeof(float));
    size_t ynumelem = yb.size();
    gzwrite(fp, (void*) (&ynumelem), sizeof(ynumelem));
    gzwrite(fp, (void*) (&yb[0]), ynumelem * sizeof(float));
    gzclose(fp);
    
    //std::ofstream fout(filepath, std::ios::out | std::ios::binary);    
    
    //fout.write((char*)&numelem, sizeof(numelem));    
    
    //fout.write((char*)&xb[0], numelem * sizeof(float));
    //fout.write((char*)&yb[0], numelem * sizeof(float));
    
    //fout.close();
}

bool bin2trackset(std::string filepath, std::vector<float>& xb, std::vector<float>& yb)
{    
    //std::ifstream fin(filepath, std::ios::in | std::ios::binary);
    gzFile fin = gzopen(filepath.c_str(),"rb");
    
    if(fin)
    {
        //fin.read((char*)&numelem, sizeof(numelem));   
        //fin.read((char*)&xb[0], numelem * sizeof(float));
        //fin.read((char*)&yb[0], numelem * sizeof(float));
        
        size_t xnumelem;        
        gzread(fin, (void*) (&xnumelem), sizeof(xnumelem));
        xb.resize(xnumelem);                
        gzread(fin, (void*) (&xb[0]), xnumelem * sizeof(float));
        
        size_t ynumelem;        
        gzread(fin, (void*) (&ynumelem), sizeof(ynumelem));
        yb.resize(ynumelem);
        gzread(fin, (void*) (&yb[0]), ynumelem * sizeof(float));

        //fin.close();
        gzclose(fin);
        return true;
    }
    else
    {
        std::cout << "failed to read " << filepath << std::endl;
        return false;
    }
}

void sample_trackset_from_vids_2files(int nb, std::vector<SequenceInfo>& seqInfs, 
                               std::string outdir, std::string fnamepattern, std::vector<std::string>& binfiles, TrackSetOptions opt)
{        
    binfiles.clear();
    int nmax_reached = 0;
    int nwinsize_reduction = 0;

    //determine sampling weights per sequence and frame
    std::vector<double> activeframes_count;
    std::vector<std::vector<float>> activeframes_flags;
    get_activeframes_count(seqInfs, activeframes_count, activeframes_flags, opt); 

    QDir().mkpath(QString::fromStdString(outdir));
    
    //sampling
    for(int m=0; m<nb; )
    {        
        //select a sequence
        //int sq = std::uniform_int_distribution<int>(0, seqInfs.size() -1)(generator);
        int sq = std::discrete_distribution<int>(activeframes_count.begin(), activeframes_count.end())(generator);

        const SequenceInfo& seqInf = seqInfs[sq];        
                           

        //int frme = std::uniform_int_distribution<int>(0, seqInf.frameinfo.size() - opt.max_track_length -1)(generator);
        int frme = std::discrete_distribution<int>(activeframes_flags[sq].begin(), activeframes_flags[sq].end())(generator);
        //std::cout << "m=" << m << " sq=" << sq << " p=" << activeframes_count[sq] << " frme=" << frme << std::endl;
        
        std::vector<float> d_vec, r_lab_track;
        std::string scene_note;
        if(sample_part_of_vid(seqInf, frme, opt, d_vec, r_lab_track, scene_note, nmax_reached, nwinsize_reduction))
        {
            //xb.push_back(d_vec);
            //yb.push_back(r_lab_track);
            //dnotes.push_back(scene_note);
            
            //writing to binary files
            std::stringstream ss;
            ss << outdir << "/" << fnamepattern << m << ".bin";
            trackset2bin(d_vec, r_lab_track, ss.str());
            binfiles.push_back(ss.str());
            
            int np = 100*m/nb;
            std::cout << "sampling and storing in binary files " << np << "%.. done";
            std::cout << "\r" << std::flush;

            m++;
        }
    }

    if(nmax_reached > 0)
    {
        std::cout << "max total length (" << opt.max_data_length << ") reached " << nmax_reached << " times!\n";
    }

    if(nwinsize_reduction > 0)
    {
        std::cout << "window size reduced " << nwinsize_reduction << " times\n";
    }

}

void sample_trackset_from_vids(int nb, std::vector<SequenceInfo>& seqInfs, 
                               std::vector<std::vector<float>>& xb, std::vector<std::vector<float>>& yb, 
                               TrackSetOptions opt)
{
    std::vector<std::string> dnotes;
    sample_trackset_from_vids(nb, seqInfs, xb, yb, dnotes, opt);
}

////////////////////////////////////////////////////////////////////////////////////////
cv::Mat draw_gttrack_clusters(std::vector<float>& xin, const int indim, std::vector<int> labin, double normimsize);

TrackSet::TrackSet(std::vector<SequenceInfo>& _seqInfs, TrackSetOptions _opt) :
    seqInfs(_seqInfs),  opt(_opt)
{
    _totalframecout = 0;

    for(auto& s: seqInfs)
    {
        _totalframecout += s.frameinfo.size();
    }

    //_totalframecout = 45; 
        
    if(seqInfs.size() > 0)
    {
        get_activeframes_count(seqInfs, activeframes_count, activeframes_flags, _opt); 
    }
}


std::vector<torch::data::Example<>> TrackSet::get_batch(size_t batchsize)
{
    //std::cout << "actual batchsize=" << batchsize << std::endl;

    std::vector<torch::data::Example<>> batch;
    batch.reserve(batchsize);

    std::vector<std::vector<float>> xtrain;
    std::vector<std::vector<float>> ytrain;
    std::vector<std::string> snotes;

    bool simulated_motion = std::uniform_real_distribution<float>(0, 1)(generator) <= opt.simul;
    
    if(simulated_motion)
    {
        if(!opt.use_appearance)
        {
            simul_trackset(batchsize, xtrain, ytrain, snotes, opt);            
        }
        else
        {
            //clock_t t_old = clock();

            simulapp_trackset(batchsize, seqInfs, xtrain, ytrain, snotes, opt);

            //std::cout << "simulation time: " << (clock() - t_old) / (double) CLOCKS_PER_SEC << std::endl;
        }
    }
    else
    {
        //sampling from the sequences
        sample_trackset_from_vids(batchsize, seqInfs, activeframes_count, activeframes_flags, xtrain, ytrain, snotes, opt);
    }

    int xdim = xtrain[0].size();
    int ydim = ytrain[0].size();
    
    //visualize a sampled tracket
    int kvis = std::uniform_int_distribution<int>(0, xtrain.size()-1)(generator);
    if(opt.visdir.size()>0)
    {
        std::vector<int> labin;
        int nx = ytrain[kvis].size()/YLABDIM;
        for(int i=0; i< nx; i++)
        {
            int y = ytrain[kvis][YLABDIM*i];
            labin.push_back(y);
        }
        int indim = xtrain[kvis].size()/nx;
        
        cv::Mat imout = draw_gttrack_clusters(xtrain[kvis], indim, labin, opt.normimsize);
                
        float fontScale = 2;
        cv::putText(imout, snotes[kvis], cv::Point(50, 40),cv::FONT_HERSHEY_PLAIN,fontScale,cv::Scalar(0,255,0), 1);
        
        cv::imwrite(opt.visdir + "/sample_trackset.png", imout);
    }
        
    //output the data
    for(int k = 0; k < xtrain.size(); k++)
    {
        for(int i = 0; i < xtrain[k].size(); i++)
        {
            if(std::isnan(xtrain[k][i]))
            {
                std::cout << "error: nan found in data\n";
            }
        }

        auto tdata = torch::from_blob(xtrain[k].data(),{1,xdim}, torch::kFloat).clone();
        auto tlab = torch::from_blob(ytrain[k].data(),{ydim,1}, torch::kFloat).clone();

        batch.push_back({tdata, tlab});
    }

    return batch;
}