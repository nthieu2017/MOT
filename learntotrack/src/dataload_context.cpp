#include "dataload_context.h"
#include <random>
#include <fstream>

extern std::default_random_engine generator;

static const std::vector<int> MaxContextWidth = {320, 640, 768, 1080, 1300};
static const std::vector<int> MaxContextHeight = {240, 480, 576, 864, 1000};  
static const float max_p2c = 0.7;

void getcontextsize(int imheight, int imwidth, float h, float w, int& context_height, int& context_width, int &L)
{
    const int nL = MaxContextWidth.size();
    L = -1;         //use the entire image as context
    context_height = imheight;
    context_width = imwidth;
        
    //too small image
    if(imwidth < MaxContextWidth[0] || imheight < MaxContextHeight[0])
    {
        return;
    }
        
    //or too big patch
    if(w >= max_p2c*imwidth || h >= max_p2c*imheight)
    {
        return;
    }
    
    if(w >= max_p2c*MaxContextWidth[nL-1] || h >= max_p2c*MaxContextHeight[nL-1])
    {
        return;
    }
    
    bool accept = false;
        
    for(int l=0; l< nL; l++ )
    {
        context_width = MaxContextWidth[l];
        context_height = MaxContextHeight[l];                        

        if(l == nL -1)
        {
            //highest level
            accept = true;
        }
        else if(w < max_p2c*context_width && h < max_p2c*context_height)
        {
            const float min_p2c = 0.1;  
            if(imwidth <= MaxContextWidth[l+1] || imheight <= MaxContextHeight[l+1])
            {
                //the next level exceeds image size
                accept = true;
            }
            else if(w < min_p2c*MaxContextWidth[l+1] ||  h < min_p2c*MaxContextHeight[l+1])
            {
                //the next level is too large
                accept = true;
            }
        }
        
        if(accept)
        {
            if(imwidth < context_width || imheight < context_height)
            {
                context_height = imheight;
                context_width = imwidth;
                L = -1;
            }
            else if(imwidth - context_width <10 && imheight - context_height<10)
            {
                context_height = imheight;
                context_width = imwidth;
                L = -1;
            }
            else
            {
                L = l;
            }
            break;
        }
        else
        {
            context_height = imheight;
            context_width = imwidth;
        }
    }
        
}

cv::Mat imread_crop_resize(cv::Mat im_rgb,   float x, float y, float w, float h, int height, int width, int typ,
                          float std_loc, float std_size, float std_intensity, float& xmin, float& ymin, float& xmax, float& ymax)
{
    //ignore samples that go beyond the image border
    if(w >0)
    {
        if(x <0 || y <0 || x + w > im_rgb.cols || y + h > im_rgb.rows)
        {
            return cv::Mat();
        }
    }

    cv::Mat imsized;
    bool success = false;
    for(int i=0; i<10; i++)
    {
        if(w<0)
        {
            //use whole image
            if(std_loc > 0 || std_size >0)
            {
                float xc = 0.5*im_rgb.cols;
                float yc = 0.5*im_rgb.rows;
                std::normal_distribution<float> rdn_loc(0, std_loc*0.01);
                float xc_nw = xc + im_rgb.cols*rdn_loc(generator);
                float yc_nw = yc + im_rgb.rows*rdn_loc(generator);

                std::normal_distribution<float> rdn_size(1, std_size*0.01);
                float w_nw = im_rgb.cols*rdn_size(generator);
                float h_nw = im_rgb.rows*rdn_size(generator);

                xmin = xc_nw - 0.5*w_nw;
                ymin = yc_nw - 0.5*h_nw;
                xmax = xmin + w_nw;
                ymax = ymin + h_nw;

                if(xmin<0) xmin = 0;
                if(ymin<0) ymin = 0;
                if(xmax > im_rgb.cols - 1) xmax  = im_rgb.cols - 1;
                if(ymax > im_rgb.rows - 1) ymax = im_rgb.rows - 1;

                try
                {
                    im_rgb(cv::Rect2f(cv::Point(xmin,ymin), cv::Point(xmax,ymax))).copyTo(imsized);

                    cv::resize(imsized, imsized, cv::Size(width,height));
                }
                catch (cv::Exception& e)
                {
//                    const char* err_msg = e.what();
//                    std::cout << "exception caught: " << err_msg << std::endl;

                    continue;
                }

            }
            else
            {
                cv::resize(im_rgb, imsized, cv::Size(width,height));
            }
        }
        else
        {
            //use cropped image
            if(std_loc > 0 || std_size >0)
            {
                float xc = x + 0.5*w;
                float yc = y + 0.5*h;

                std::normal_distribution<float> rdn_loc(0, std_loc*0.01);
                float xc_nw = xc + w*rdn_loc(generator);
                float yc_nw = yc + h*rdn_loc(generator);

                std::normal_distribution<float> rdn_size(1, std_size*0.01);
                float w_nw = w*rdn_size(generator);
                float h_nw = h*rdn_size(generator);

                xmin = xc_nw - 0.5*w_nw;
                ymin = yc_nw - 0.5*h_nw;

                xmax = xmin + w_nw;
                ymax = ymin + h_nw;
            }
            else
            {
                xmin = x;
                ymin = y;
                xmax = xmin + w -1;
                ymax = ymin + h -1;
            }

            //        if(xmin <0 || ymin <0 || xmax >= im_rgb.cols || ymax >= im_rgb.rows)
            //        {
            //            std::cout <<"box goes outside image limits:" << xmin << " " << ymin << " "
            //                     << im_rgb.cols - xmax << " " << im_rgb.rows - ymax << std::endl;
            //        }
            if(xmin<0) xmin = 0;
            if(ymin<0) ymin = 0;
            if(xmax > im_rgb.cols - 1) xmax  = im_rgb.cols - 1;
            if(ymax > im_rgb.rows - 1) ymax = im_rgb.rows - 1;

            try
            {
                im_rgb(cv::Rect2f(cv::Point(xmin,ymin), cv::Point(xmax,ymax))).copyTo(imsized);
                cv::resize(imsized, imsized, cv::Size(width,height));
            }
            catch(cv::Exception& e)
            {
//                const char* err_msg = e.what();
//                std::cout << "exception caught: " << err_msg << std::endl;

                continue;
            }
        }

        success = true;
        break;
    }

    if(!success)
    {
        std::cout << "failed generating sample image patch\n";
        return cv::Mat();
    }

    if(typ==CV_8U)
    {
        cv::cvtColor(imsized, imsized, cv::COLOR_RGB2GRAY);
    }

    if(std_intensity>0)
    {
        std::normal_distribution<float> rdn_intensity(1, std_intensity*0.01);
        float scale  = rdn_intensity(generator);
        for( int i = 0; i < imsized.rows; i++ )
        {
            for( int j = 0; j < imsized.cols; j++ )
            {
                cv::Vec3b v = imsized.at<cv::Vec3b>(i,j);
                imsized.at<cv::Vec3b>(i,j) = v*scale;
            }
        }
    }


    return imsized;
}

cv::Mat imread_crop_resize(cv::Mat im_rgb,   float x, float y, float w, float h, int height, int width, int typ,
                          float std_loc, float std_size, float std_intensity)
{
    float xmin, ymin, xmax, ymax;
    return imread_crop_resize(im_rgb, x, y, w, h, height, width, typ,
                          std_loc, std_size, std_intensity, xmin, ymin, xmax, ymax);
}


struct ContextAnchorArray
{
    std::vector<int> start_x, start_y;
    std::vector<float> ox, oy;
    int anchor_width, anchor_height;
    float step_x, step_y;
    
    int size()
    {
        return start_x.size()*start_y.size();
    }
    
    int size_x()
    {
        return start_x.size();
    }
    
    int size_y()
    {
        return start_y.size();
    }
};

ContextAnchorArray create_anchor_array(int imheight, int imwidth, int L)
{
    ContextAnchorArray caa;
    
    if(L>=0)
    {
        caa.anchor_width = MaxContextWidth[L];
        caa.anchor_height = MaxContextHeight[L];
        
        float stepx = (1 - max_p2c)*caa.anchor_width;
        int nx = 1 + std::ceil((imwidth - caa.anchor_width)/stepx);
        stepx = (imwidth - caa.anchor_width)/(float)nx;
        caa.step_x = stepx;
        for(int s=0; s < nx; s++)
        {
            int sx = s*stepx;
            if(sx > imwidth - caa.anchor_width) sx = imwidth - caa.anchor_width;
            caa.start_x.push_back(sx);
            caa.ox.push_back(sx + 0.5*caa.anchor_width);
        }
        
        
        float stepy = (1 - max_p2c)*caa.anchor_height;
        int ny = 1 + std::ceil((imheight - caa.anchor_height)/stepy);
        stepx = (imheight - caa.anchor_height)/(float)ny;
        caa.step_y = stepy;
        for(int s=0; s < ny; s++)
        {
            int sy = s*stepy;
            if(sy > imheight - caa.anchor_height) sy = imheight - caa.anchor_height;
            caa.start_y.push_back(sy);
            caa.oy.push_back(sy + 0.5*caa.anchor_height);
        }
    }
    else
    {
        caa.anchor_width = imwidth;
        caa.anchor_height = imheight;
        caa.start_x.push_back(0);
        caa.start_y.push_back(0);
        caa.ox.push_back(0.5*imwidth);
        caa.oy.push_back(0.5*imheight);
        caa.step_x = 0;
        caa.step_y = 0;
    }
    
    return caa;
}

void split_im2contexts(cv::Mat im, std::vector<std::vector<float>>& patches, int outheight, int outwidth, 
                       std::vector<cv::Mat>& imcontexts, std::vector<std::vector<std::vector<float>>>& boxes)
{
    std::map<int, ContextAnchorArray> anchs;
    std::map<int, std::vector<int>> imidxs;
    
    //assign each input patch to an anchor
    for(int i=0; i< patches.size(); i++)
    {
        //determine context width,height
        float x = patches[i][0];
        float y = patches[i][1];
        float w = patches[i][2];
        float h = patches[i][3];
        
        if(x <0 || x + w > im.cols || y <0 || y + h > im.rows || w<0 || h<0)
        {
            continue;
        }
        
        //std::cout << x << " " << y << " " << w << " " << h << " " << std::endl;
        
        int context_width, context_height, L;
        getcontextsize(im.rows, im.cols, h, w, context_height, context_width, L);
        
        //std::cout << "L=" << L << std::endl;
        
        if(anchs.find(L) == anchs.end())
        {
            //create anchors
            anchs[L] = create_anchor_array(im.rows, im.cols, L);
            imidxs[L] = std::vector<int>(anchs[L].size(), -1);
        }
        
        //std::cout << "nx=" << anchs[L].size_x() << " ny=" << anchs[L].size_y() << std::endl;
        
        //determine location of the closest anchor
        int ix, iy;
        
        if(L<0)
        {
            ix = iy = 0;
        }
        else
        {
            float ox = x + 0.5*w;
            float oy = y + 0.5*h;
            int nLx = anchs[L].size_x();
            if(ox < anchs[L].ox[0]) ix = 0;
            else if(ox > anchs[L].ox[nLx-1]) ix = nLx-1;
            else ix = 0.5 + (ox - anchs[L].ox[0])/anchs[L].step_x;

            int nLy = anchs[L].size_y();
            if(oy < anchs[L].oy[0]) iy = 0;
            else if(oy > anchs[L].oy[nLy-1]) iy = nLy-1;
            else iy = 0.5 + (oy - anchs[L].oy[0])/anchs[L].step_y;
        }
        
        //std::cout << "ix=" << ix << " iy=" << iy << std::endl;
        
        int ixy = iy*anchs[L].size_x() + ix;
        int x_anch = anchs[L].start_x[ix];
        int y_anch = anchs[L].start_y[iy];
        int anch_w = anchs[L].anchor_width;
        int anch_h = anchs[L].anchor_height;
        
        //std::cout << "ixy=" << ixy << std::endl;
        
        if(imidxs[L][ixy] < 0)
        {   
            //if this context has not been cropped
            float std_loc=0, std_size=0, std_intensity=0;
            
            cv::Mat imctx = L < 0 ? imread_crop_resize(im,   -1, -1, -1, -1, 
                        outheight, outwidth, CV_8UC3, std_loc, std_size, std_intensity) :
                    imread_crop_resize(im,   x_anch, y_anch, anch_w, anch_h, 
                        outheight, outwidth, CV_8UC3, std_loc, std_size, std_intensity);
            
            imcontexts.push_back(imctx);
            imidxs[L][ixy] = imcontexts.size() - 1;        //save the index in the context list
            
            boxes.push_back(std::vector<std::vector<float>>());
        }
        int idx = imidxs[L][ixy];
        
        //std::cout << "idx=" << idx << std::endl;
        
        double scale_w = outwidth/(double)anch_w;
        double scale_h = outheight/(double)anch_h;
        
        float x1 = (x - x_anch)*scale_w;
        float y1 = (y - y_anch)*scale_h;
        float x2 = (x + w -1 - x_anch)*scale_w;
        float y2 = (y + h -1 - y_anch)*scale_h;
        
        std::vector<float> vb = {i, x1, y1, x2, y2};
        boxes[idx].push_back(vb);
    }
}

