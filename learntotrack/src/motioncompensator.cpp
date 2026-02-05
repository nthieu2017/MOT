/* -----------------------------------------------------------------------------
*
 *                   ===== Boeing Proprietary =====
*
*  Copyright (c) 2017-2019 The Boeing Company  All rights reserved.  This
*  program or documentation contains proprietary confidential information and
*  trade secrets of The Boeing Company.  Reverse engineering of object code is
*  prohibited.  Use of copyright notice is precautionary and does not imply
*  publication.  Any unauthorized use, reproduction or transfer of this
*  program is strictly prohibited.
*
*  RESTRICTED RIGHTS NOTICE
*
*  Use, duplication, or disclosure by the Government is subject to
*  restrictions as set forth in subdivision (b)(3)(ii) of the Rights in
*  Technical Data and Computer Software clause at 252.227-7013.
*
*  This source code may not be redistributed or transferred to any person,
*  program or agency (including Government agencies) without written permission
*  from The Requirements Foundry Configuration Manager and a duly executed
 *  Boeing-approved license agreement.
*
* -------------------------------------------------------------------------- */

#include "motioncompensator.h"

#include <time.h>

#ifdef useCuda
#include "opencv2/xfeatures2d/cuda.hpp"
#include "opencv2/cudafeatures2d.hpp"
#endif

namespace TS
{

hFrameMotionEstimator::hFrameMotionEstimator(bool _useCuda) : useGpu(_useCuda)
{
    nf = 0;

    SURFminHessian = 100;
    SURFnOctaves = 4;
    SURFnOctaveLayers = 3;

    if(useGpu)
    {
#ifdef useCuda
        SURFdetectorGPU = cv::Ptr<cv::cuda::SURF_CUDA>(new cv::cuda::SURF_CUDA(SURFminHessian, SURFnOctaves, SURFnOctaveLayers, false));
#endif
    }
    else
    {
        SURFdetector = cv::xfeatures2d::SURF::create( SURFminHessian, SURFnOctaves, SURFnOctaveLayers, false );
    }
    mindistScale = 2.5;
    ransacReprojThreshold = 3;
    RANSACmaxIters = 200;
    RANSACconfidence = 0.995;

    MaxLocalDisplace = 60;
    MaxDisplaceAfterWarp = 3;

    downsampling = 0;
}

void hFrameMotionEstimator::update_motion_model(cv::Mat immem)
{
    if(nf<=0)
    {
        set_im_ini(immem);
    }
    else
    {
        update_motion_model_sub(immem);

        if(nf % oldim_update_rate ==0) set_imold();     //to reduce the number of updates of imold which may reduce accumulation of errors
    }

    nf++;
}

void hFrameMotionEstimator::set_im_ini(cv::Mat immem)
{
    cv::Mat imold;
    if(immem.channels()>1)
    {
        cv::cvtColor(immem,imold,cv::COLOR_RGB2GRAY);
    }
    else
    {
        imold = immem;
    }

    imwidth = immem.cols;
    imheight = immem.rows;
    ox = imwidth/2;
    oy = imheight/2;

    if(imwidth > 1000)
    {
        downsampling = 1;
        cv::pyrDown(imold, imold);
    }

    if(useGpu)
    {
#ifdef useCuda
        cv::cuda::GpuMat img(imold);
        cv::cuda::SURF_CUDA surf(SURFminHessian, SURFnOctaves, SURFnOctaveLayers, false);//, float _keypointsRatio=0.01f, bool _upright = false);

        if(sort_keypoints_GPU)
        {
            surf(img, cv::cuda::GpuMat(), keypoints_old);

            std::sort(keypoints_old.begin(), keypoints_old.end(),
                      [](cv::KeyPoint& p1, cv::KeyPoint& p2) {return p1.response > p2.response;});

            surf(img, cv::cuda::GpuMat(), keypoints_old, descriptors_oldGPU, true);

            descriptors_oldGPU.download(descriptors_old);

        }
        else
        {
            cv::cuda::GpuMat keypointsGPU;
            surf(img, cv::cuda::GpuMat(), keypointsGPU, descriptors_oldGPU);

            surf.downloadKeypoints(keypointsGPU, keypoints_old);
            descriptors_oldGPU.download(descriptors_old);
        }
#endif
    }
    else
    {
        SURFdetector->detectAndCompute(imold, cv::noArray(), keypoints_old, descriptors_old );
    }


    Hmg = cv::Mat::eye(3,3,CV_64F);
    Hmg.copyTo(Hmgold);
}

void hFrameMotionEstimator::set_imold()
{
    //imnew.copyTo(imold);
    keypoints_old = keypoints_new;

    if(useGpu)
    {
#ifdef useCuda
        descriptors_newGPU.copyTo(descriptors_oldGPU);
#endif
    }

    descriptors_new.copyTo(descriptors_old);

    Hmg.copyTo(Hmgold);
}

void hFrameMotionEstimator::update_motion_model_sub(cv::Mat immem)
{
    degenerative = false;

    cv::Mat imnew;
    if(immem.channels()>1)
    {
        cv::cvtColor(immem,imnew, cv::COLOR_RGB2GRAY);
    }
    else
    {
        imnew = immem;
    }

    if(downsampling >0)
    {
        cv::pyrDown(imnew, imnew);
    }

    //detecting SURF features
    if(useGpu)
    {
#ifdef useCuda
        cv::cuda::GpuMat img(imnew);
        cv::cuda::SURF_CUDA surf(SURFminHessian, SURFnOctaves, SURFnOctaveLayers, false);//, float _keypointsRatio=0.01f, bool _upright = false);

        if(sort_keypoints_GPU)
        {
            surf(img, cv::cuda::GpuMat(), keypoints_new);

            std::sort(keypoints_new.begin(), keypoints_new.end(),
                      [](cv::KeyPoint& p1, cv::KeyPoint& p2) {return p1.response > p2.response;});

            surf(img, cv::cuda::GpuMat(), keypoints_new, descriptors_newGPU, true);

            descriptors_newGPU.download(descriptors_new);

        }
        else
        {
            cv::cuda::GpuMat keypointsGPU;
            surf(img, cv::cuda::GpuMat(), keypointsGPU, descriptors_newGPU);

            surf.downloadKeypoints(keypointsGPU, keypoints_new);
            descriptors_newGPU.download(descriptors_new);
        }
#endif
    }
    else
    {
        SURFdetector->detectAndCompute(imnew, cv::noArray(),keypoints_new, descriptors_new );
    }

    //std::cout << keypoints_new.size() << " keypoints:" << keypoints_new[0].pt << " " << keypoints_new[1].pt << std::endl;

    //feature matching
    std::vector<std::vector<int> > cpair;

    std::vector< cv::DMatch > matches;

    if(useGpu && descriptors_old.rows < 5000)
    {
#ifdef useCuda
        cv::Ptr< cv::cuda::DescriptorMatcher > gpumatcher = cv::cuda::DescriptorMatcher::createBFMatcher();
        gpumatcher->match(descriptors_oldGPU, descriptors_newGPU, matches);

        if(sort_keypoints_GPU)
        {
            std::sort(matches.begin(), matches.end(),
                      [](cv::DMatch& m1, cv::DMatch& m2) {return m1.distance < m2.distance;});
            std::random_shuffle(matches.begin(), matches.end());
        }
#endif
    }
    else
    {
        cv::FlannBasedMatcher matcher;
        matcher.match( descriptors_old, descriptors_new, matches );
    }

    double max_dist = 0; double min_dist = 100000000;

    //-- Quick calculation of max and min distances between descriptor vectors
    for( int i = 0; i < matches.size(); i++ )
    {
        double dist = matches[i].distance;
        if( dist < min_dist ) min_dist = dist;
        if( dist > max_dist ) max_dist = dist;
    }


    //-- Draw only "good" matches (i.e. whose distance is less than mindistScale*min_dist,
    //-- or a small arbitary value ( 0.02 ) in the event that min_dist is very
    //-- small)
    //-- PS.- radiusMatch can also be used here.
    std::vector< cv::DMatch > good_matches;
    std::vector<cv::Point2f> src_points, dst_points;

    const  int minimumMatches = 25;
    double minDistSc = mindistScale;
    double maxdisplace = MaxLocalDisplace;

    for(int k=0; k<5; k++)
    {
        minDistSc = mindistScale;
        for(int m=0; m< 3; m++)
        {
            good_matches.clear();
            src_points.clear();
            dst_points.clear();

            for( int i = 0; i < matches.size(); i++ )
            {
                if(matches[i].distance <= minDistSc*cv::max(min_dist, 0.02) )
                {
                    int qrIdx = matches[i].queryIdx;
                    int trIdx = matches[i].trainIdx;

                    if(qrIdx <keypoints_old.size() && trIdx < keypoints_new.size())
                    {
                        cv::Point2f querypoint = keypoints_old[qrIdx].pt;
                        cv::Point2f trainpoint = keypoints_new[trIdx].pt;

                        if(cv::norm(querypoint - trainpoint) < maxdisplace)
                        {
                            good_matches.push_back( matches[i]);

                            //*h_out << "qidx=" << matches[i].queryIdx << " tidx=" << matches[i].trainIdx << std::endl;

                            std::vector<int> p;
                            p.resize(4);
                            p[0] = querypoint.x; p[1] = querypoint.y;
                            p[2] = trainpoint.x; p[3] = trainpoint.y;
                            cpair.push_back(p);

                            dst_points.push_back(querypoint);
                            src_points.push_back(trainpoint);
                        }
                    }
                }
            }
            if (good_matches.size()>=minimumMatches)
            {
                break;
            }

            minDistSc += 1.0;
        }
        if (good_matches.size()>=minimumMatches && good_matches.size() > 0.4*matches.size())
        {
            break;
        }
        maxdisplace += 60;
    }

    //std::cout << "nf=" << nf << " pairs=" << good_matches.size() << " " << matches.size() << " " << min_dist<< " maxdisplace=" << maxdisplace << std::endl;

//    std::cout << "n=" << src_points.size() << " ";
//    for(int i=0; i< 10 && i< src_points.size(); i++)
//    {
//        std::cout << "(" << src_points[i] << "," << dst_points[i] << ")";
//    }
//    std::cout << std::endl;


    if(good_matches.size()<minimumMatches)						//too few correspondeces
    {
        std::cout << "too few feature points frame" << nf << ": " << good_matches.size() << " good matches out of " << matches.size() << std::endl;

        //TODO
        //nf = -1;			//restart???
    }
    else
    {
        if(downsampling)
        {
            //upsampling
            for(int i=0; i< src_points.size(); i++)
            {
                dst_points[i] = 2*dst_points[i];
                src_points[i] = 2*src_points[i];
                for(int j=0; j<4; j++) cpair[i][j] = 2*cpair[i][j];
            }
        }

        if(motion_model == TRANSLATION)
        {
            dHmg = find_ransac_translation(src_points, dst_points, RANSACmaxIters, MaxDisplaceAfterWarp);
        }
        else
        {
            dHmg = cv::findHomography(src_points, dst_points, cv::RANSAC, MaxDisplaceAfterWarp,
                                  cv::noArray(), RANSACmaxIters, RANSACconfidence);
        }
        //std::cout << dHmg << std::endl;

        //visualization
//        if(nf>90 && nf < 120)
//        {
//            cv::Mat imout;
//            draw_homographic_flow(immem, imout, src_points, dHmg);

//            std::stringstream ss;
//            ss << "flow" << nf << ".png";
//            cv::imwrite(ss.str(), imout);

//            draw_displacement(immem, imout, src_points, dst_points);
//            ss.str("");
//            ss << "displ" << nf << ".png";
//            cv::imwrite(ss.str(), imout);
//        }

        if(!dHmg.empty())
        {
            Hmg = Hmgold*dHmg;
            Hmg /= Hmg.at<double>(2,2);


            ///check for degeneration
            double det = cv::determinant(Hmg);
            if(det < 1e-7 || det > 1e7)
            {
                //if so reset
                degenerative = true;
                Hmg = dHmg / dHmg.at<double>(2,2);
                Hmgold = cv::Mat::eye(3,3,CV_64F);

                std::cout << "homography reset\n";
            }
        }

            //*h_out << "dHmg=" << cv::determinant(dHmg) << " Hmg=" << cv::determinant(Hmg) << std::endl;

    }
}


cv::Mat hFrameMotionEstimator::motion_param() const
{
    cv::Mat x;
    Hmg.copyTo(x);
    return x;
}

cv::Mat hFrameMotionEstimator::frame2frame_param() const
{
    cv::Mat x;
    dHmg.copyTo(x);
    return x;
}

void hFrameMotionEstimator::get_current_keypoints(std::vector<cv::KeyPoint>& keypts, cv::Mat& descriptors) const
{
    keypts.clear();
    for(auto & p : keypoints_new)
    {
        keypts.push_back(p);
    }
    descriptors_new.copyTo(descriptors);
}

/////////////////////////////////////////////////////////////////

cv::Mat RelativeHomography(cv::Mat curPose, cv::Mat refPose)
{
    cv::Mat relativePose;

    relativePose = refPose.inv()*curPose;
    relativePose /= relativePose.at<double>(2,2);

    return relativePose;
}

////////////////////////////////////////////////////////////////////////

void draw_homographic_flow(cv::Mat im, cv::Mat& out, const std::vector<cv::Point2f>& src_points, cv::Mat H)
{
    im.copyTo(out);
    cv::Matx33f _H = H;
    for(auto & p : src_points)
    {
        cv::Point3f wp3 = _H*cv::Point3f(p.x, p.y, 1);
        wp3 = wp3*(1.0/wp3.z);
        cv::Point2f wp(wp3.x, wp3.y);
        cv::drawMarker(out, p,cv::Scalar(255,0,255));
        cv::line(out, wp, p, cv::Scalar(0,255,0));
    }
}

void draw_displacement(cv::Mat im, cv::Mat& out, const std::vector<cv::Point2f>& src_points, std::vector<cv::Point2f>& dst_points)
{
    im.copyTo(out);
    for(int i=0; i<src_points.size(); i++)
    {
        cv::drawMarker(out, src_points[i],cv::Scalar(255,0,255));
        cv::line(out, dst_points[i], src_points[i], cv::Scalar(0,0,255));
    }
}


/////////////////////////////////////////////////////////////////////////////

// th: upper bound for displacement between two matched points

cv::Mat find_ransac_translation(const std::vector<cv::Point2f>& src_points, const std::vector<cv::Point2f>& dst_points, int nit, double th)
{
    int n = src_points.size();

    float Tx_min, Ty_min;
    //ransac
    int nemin = n+1;
    for(int nt=0; nt<nit; nt++ )
    {
        //pick a point pair
        int k = rand() % n;
        float Tx = dst_points[k].x - src_points[k].x;
        float Ty = dst_points[k].y - src_points[k].y;

        int ne = 0;
        for(int i=0; i<n; i++)
        {
            double dx = dst_points[i].x - src_points[i].x -Tx;
            double dy = dst_points[i].y - src_points[i].y -Ty;
            if(fabs(dx)>th || fabs(dy)>th) ne++;
        }

        if(ne<nemin)
        {
            nemin = ne;
            Tx_min = Tx;
            Ty_min = Ty;
        }

    }

    cv::Mat hmg = cv::Mat::eye(3,3,CV_64F);

    hmg.at<double>(0,2) = Tx_min;
    hmg.at<double>(1,2) = Ty_min;

    return hmg;

}


}
