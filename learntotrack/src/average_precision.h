#ifndef AVERAGE_PRECISION_H
#define AVERAGE_PRECISION_H

#include<vector>

double computeAP(std::vector<int>& imids, std::vector<int>& dindx, int qID);
std::vector<bool> RecallAtK(std::vector<int>& imids, std::vector<int>& dindx, int qID, std::vector<int>& kvec);

#endif // AVERAGE_PRECISION_H
