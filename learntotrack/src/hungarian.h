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

#ifndef HUNGARIAN_H
#define HUNGARIAN_H

#include "opencv2/opencv.hpp"


void hungarian_cv(cv::Mat& C, std::vector<int>& job);


#endif // HUNGARIAN_H
