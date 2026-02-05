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

#include <stdio.h>
#include <stdlib.h>
#include "opencv2/opencv.hpp"


static void errorout(char *msg)
{
    fprintf(stderr,"%s\n", msg);
}

static double* dvector(int nl,int nh)
{
    if(nl<=nh)
    {
        double*v;

        v=(double*)malloc((unsigned) (nh-nl+1)*sizeof(double));
        if (!v)
        {
            errorout("allocation failure in vector()");
            return NULL;
        }
        return v-nl;
    }
    else return NULL;
}

static void free_dvector(double*v,int nl,int nh)
{
    if(nl<=nh) free((char*) (v+nl));
}


static int *ivector(int nl,int nh)
{
    if(nl<=nh)
    {
        int *v;

        v=(int *)malloc((unsigned) (nh-nl+1)*sizeof(int));
        if (!v) errorout("allocation failure in ivector()");
        return v-nl;
    }
    else return NULL;
}

static void free_ivector(int *v,int nl,int nh)
{
    if(nl<=nh)   free((char*) (v+nl));
}

static double**dmatrix(int nrl,int nrh,int ncl,int nch)
{
        int i;
        double**m;

        if(nrl<=nrh && ncl <=nch)
        {
            m=(double**) malloc((unsigned) (nrh-nrl+1)*sizeof(double*));
            if (!m)
            {
                errorout("allocation failure 1 in matrix()");
                return NULL;
            }
            m -= nrl;

            int w = nch-ncl+1;
            double *p = (double*) malloc(w*(nrh-nrl+1)*sizeof(double));
            if (!p)
                {
                    errorout("allocation failure 2 in dmatrix()");
                    return NULL;
                }
            p -= ncl;
            for(i=nrl;i<=nrh;i++)
            {
                m[i] = p;
                p += w;
            }
        }
        else m=NULL;

        return m;
}

static void free_dmatrix(double**m,int nrl,int nrh,int ncl,int nch)
{
    if(nrl<=nrh && ncl <=nch)
    {
        free((char*) (m[nrl]+ncl));
        free((char*) (m+nrl));
    }
}

static int** imatrix(int nrl,int nrh,int ncl,int nch)
{
        int i, **m;

        if(nrl<=nrh && ncl <=nch)
        {
            m=(int**) malloc((unsigned) (nrh-nrl+1)*sizeof(int*));
            if (!m)
            {
                errorout("allocation failure 1 in imatrix()");
                return NULL;
            }
            m -= nrl;

            int w = nch-ncl+1;
            int *p = (int*) malloc(w*(nrh-nrl+1)*sizeof(int));
            if (!p)
                {
                    char st[100];
                    sprintf(st,"allocation failure 2 in imatrix(): %i bytes\n",w*(nrh-nrl+1)*sizeof(int));
                    errorout(st);
                    return NULL;
                }
            p -= ncl;
            for(i=nrl;i<=nrh;i++)
            {
                m[i] = p;
                p += w;
            }
        }
        else m=NULL;

        return m;
}

static void free_imatrix(int **m, int nrl,int nrh,int ncl,int nch)
{
    if(nrl<=nrh && ncl <=nch)
    {
        free((char*) (m[nrl]+ncl));
        free((char*) (m+nrl));
    }
}

static void step1(double **C, const int N, int &stepnum)
{
	/* For each row of the matrix, find the smallest element 
	   and subtract it from every element in its row. Go to step 2*/
	for(int i=1; i<=N; i++)
	{
		double cmin = C[i][1];
		for(int j=2; j<=N; j++) 
			if(cmin>C[i][j]) cmin = C[i][j];
		for(int j=1; j<=N; j++) C[i][j] -= cmin;
	}
	stepnum = 2;
}

static void step2(double **C, const int N, int **M, int *R_cov, int *C_cov, int &stepnum)
{
	/* Find a zero (Z) in the resulting matrix.  If there is no starred zero in its row or column, star Z. 
	   Repeat for each element in the matrix. Go to Step 3.  */
	/*  We check to see if C(i,j) is a zero value and if its column or row is not already covered.  
	   If not then we star this zero (i.e. set M(i,j)=1) and cover its row and column 
	   (i.e. set R_cov(i)=1 and C_cov(j)=1).  
	   Before we go on to Step 3, we uncover all rows and columns so that we 
	   can use the cover vectors to help us count the number of starred zeros. */
	for(int i=1; i<=N; i++)
		for(int j=1; j<=N; j++)
		if(C[i][j]==0 && C_cov[j]==0 && R_cov[i]==0)
		{
			M[i][j] = 1;
			R_cov[i] = 1;
			C_cov[j] = 1;
		}
	for(int i=1; i<=N; i++) R_cov[i] = 0;
	for(int j=1; j<=N; j++) C_cov[j] = 0;
	stepnum = 3;
}

static void step3(double **C, const int N, int **M, int *C_cov, int &stepnum)
{
	/* Cover each column containing a starred zero.  If all m columns are covered, the starred zeros 
	describe a complete set of unique assignments.  In this case, Go to DONE, otherwise, Go to Step 4. 
	Once we have searched the entire cost matrix, we count the number of independent zeros found.  
	If we have found (and starred) K independent zeros then we are done.  If not we proceed to Step 4. */
	int count = 0;
	for(int j=1; j<=N; j++)
	{
		for(int i=1; i<=N; i++)	
			if(M[i][j]==1) 
			{
				C_cov[j]=1;
				break;
			}
		count += C_cov[j];
	}
	stepnum = count>=N ? 7 : 4;
}

static void step4(double **C, const int N, int **M, int *R_cov, int *C_cov,
				  int& Z0_r, int& Z0_c, int &stepnum)
{
	/*Find a noncovered zero and prime it.  If there is no starred zero in the row containing this primed zero, 
	Go to Step 5.  Otherwise, cover this row and uncover the column containing the starred zero. 
	Continue in this manner until there are no uncovered zeros left. 
	Save the smallest uncovered value and Go to Step 6. */
	int done = 0;
	while(!done)
	{
		int col = 0;
		int row = 0;
		//find zeros
		int found = 0;
		for(int i=1; i<=N && !found; i++)
			for(int j=1; j<=N && !found; j++)
				if(C[i][j]==0 && R_cov[i]==0 && C_cov[j]==0)
				{
					row=i;
					col=j;
					found = 1;
				}

		if(row==0)		//no uncovered zeros found
		{
			done = 1;
			stepnum = 6;
		}
		else
		{
			M[row][col] = 2;
			int starfound=0;
			for(int j=1; j<=N; j++) 
				if(M[row][j]==1) 
				{ 
					starfound =1;
					col = j;
					break;
				}
			if(starfound)
			{
				R_cov[row] = 1;
				C_cov[col] = 0;
			}
			else
			{
				done = 1;
				stepnum = 5;
				Z0_r = row;
				Z0_c = col;
			}
		}
	}
}

static void step5(double **C, const int N, int **M, int *R_cov, int *C_cov,
				  int Z0_r, int Z0_c, int *path_r, int *path_c, int &stepnum)
{
	/*Construct a series of alternating primed and starred zeros as follows.  
	Let Z0 represent the uncovered primed zero found in Step 4.  
	Let Z1 denote the starred zero in the column of Z0 (if any). 
	Let Z2 denote the primed zero in the row of Z1 (there will always be one).  
	Continue until the series terminates at a primed zero that has no starred zero in its column.  
	Unstar each starred zero of the series, star each primed zero of the series, 
	erase all primes and uncover every line in the matrix.  Return to Step 3.*/
	int count = 1;
	path_r[count] = Z0_r;
	path_c[count] = Z0_c;
	int done = 0;

	while(!done)
	{
		//find star in column path_c[count]
		int c = path_c[count];
		int r = 0;
		for(int i=1; i<=N; i++)
			if(M[i][c]==1) 
			{
				r = i;
				break;
			}
		if(r>0)
		{
			count++;
			path_r[count] = r;
			path_c[count] = path_c[count-1];
		}
		else 
			done = 1;

		if(!done)
		{
			//find prime in row path_r[count]
			r = path_r[count];
			for(int j=1; j<=N; j++)
				if(M[r][j]==2)
				{
					c = j;
					break;
				}
			count++;
			path_r[count] = path_r[count-1];
			path_c[count] = c;
		}
	}

	//convert path: starred-> unstarred, primed->starred
	for(int k=1; k<=count; k++)
		M[path_r[k]][path_c[k]] = M[path_r[k]][path_c[k]]==1 ? 0 : 1;		
	
	//erase all primes
	for(int i=1; i<=N; i++)
		for(int j=1; j<=N; j++) 
			if(M[i][j]==2) M[i][j] = 0;
	//uncover
	for(int i=1; i<=N; i++) R_cov[i] = 0;
	for(int j=1; j<=N; j++) C_cov[j] = 0;

	stepnum = 3;
}

static void step6(double **C, const int N, int **M, int *R_cov, int *C_cov, int &stepnum)
{
	/*Add the value found in Step 4 to every element of each covered row, 
	and subtract it from every element of each uncovered column.  
	Return to Step 4 without altering any stars, primes, or covered lines. 
	Notice that this step uses the smallest uncovered value in the cost matrix to modify the matrix.  
	Even though this step refers to the value being found in Step 4 it is more convenient to wait until 
	you reach Step 6 before searching for this value.  
	It may seem that since the values in the cost matrix are being altered, 
	we would lose sight of the original problem.  
	However, we are only changing certain values that have already been tested and found not 
	to be elements of the minimal assignment.  
	Also we are only changing the values by an amount equal to the smallest value in the cost matrix, 
	so we will not jump over the optimal (i.e. minimal assignment) with this change. */

	double minval;
	int ini = 1;
	for(int i=1; i<=N; i++)
		for(int j=1; j<=N; j++) 
			if(R_cov[i]==0 && C_cov[j]==0)
			{
				if(ini)
				{
					minval = C[i][j];
					ini = 0;
				}
				else
					if(minval > C[i][j]) minval = C[i][j];
			}

	for(int i=1; i<=N; i++)
		for(int j=1; j<=N; j++) 
		{
			if(R_cov[i]==1) C[i][j] += minval;
			if(C_cov[j]==0) C[i][j] -= minval;
		}
	stepnum = 4;
}

/*
 * Implementation of the Hungarian algorithm: assigning one of n workers to one of m jobs 
 *
 * Input:
 * C[1..n][1..m]: cost matrix 
 * 
 * Output:
 *	job[1..n] where job[i] is the job of worker i
 *  In case worker i has no job then job[i]>m
 */
void hungarian(double **C, const int n, const int m, int *job)
{
	/*
	FILE *fid = fopen("hungarian.txt","wt");
	for(int i=1; i<=n; i++)
	{
		for(int j=1; j<=m; j++) fprintf(fid,"%7.2f ",C[i][j]); fprintf(fid,"\n");
	}
	fprintf(fid,"\n");
	*/

	const int N = n>m ? n : m;
	//compute the maximum of cost
	double maxcost = C[1][1];
	for(int i=1; i<=n; i++)
		for(int j=1; j<=m; j++)
			if(maxcost<C[i][j]) maxcost = C[i][j];

	//normalize to square matrix and fill the additional entries with maxcost
	double **CN = dmatrix(1,N,1,N);
	for(int i=1; i<=N; i++)
		for(int j=1; j<=N; j++)
			if(i<=n && j<=m)
				CN[i][j] = C[i][j];
			else
				CN[i][j] = maxcost+1;

	int **M = imatrix(1,N,1,N);					//mask matrix used to star and prime zeros in the cost matrix
												//M[i][j]=1 if C[i][j] is a starred zero
												//M[i][j]=2 if C[i][j] is a primed zero
	for(int i=1; i<=N; i++)
		for(int j=1; j<=N; j++)
			M[i][j] = 0;

	int *R_cov = ivector(1,N);					//used to cover the rows
	int *C_cov = ivector(1,N);					//used to cover the columns
	for(int i=1; i<=N; i++) R_cov[i] = 0;
	for(int j=1; j<=N; j++) C_cov[j] = 0;

	int Z0_r, Z0_c;								//use for communication between steps 4 and 5

	int *path_r = ivector(1,2*N);				// used to construct a series of alternating primed and starred zeros in step 5
	int *path_c = ivector(1,2*N);

	int done = 0;
	int stepnum = 1;
	while(!done)
	{
		switch(stepnum)
		{
		case 1:
			step1(CN,N,stepnum);
			break;
		case 2:
			step2(CN,N,M,R_cov,C_cov,stepnum);
			break;
		case 3:
			step3(CN,N,M,C_cov,stepnum);
			break;
		case 4:
			step4(CN,N,M,R_cov,C_cov,Z0_r, Z0_c, stepnum);
			break;
		case 5:
			step5(CN, N, M, R_cov, C_cov, Z0_r, Z0_c, path_r, path_c, stepnum);
			break;
		case 6:
			step6(CN,N,M,R_cov,C_cov,stepnum);
			break;
		default:
			done = 1;
		}
	}

	//job assignment is indicated by starred zeros
	for(int i=1; i<=n; i++)
	{
		for(int j=1; j<=N; j++) 
			if(M[i][j]==1) 
			{
				job[i] = j;
				break;
			}
	}

	/*
	for(int i=1; i<=n; i++)
	{
		for(int j=1; j<=m; j++) fprintf(fid,"%7.2f ",CN[i][j]); fprintf(fid,"\n");
	}
	fprintf(fid,"\n");
	for(int i=1; i<=n; i++)
	{
		for(int j=1; j<=m; j++) fprintf(fid,"%4i ",M[i][j]); fprintf(fid,"\n");
	}
	fclose(fid);
	*/

	free_imatrix(M,1,N,1,N);
	free_ivector(R_cov,1,N);
	free_ivector(C_cov,1,N);
	free_dmatrix(CN,1,N,1,N);

	free_ivector(path_r,1,2*N);
	free_ivector(path_c,1,2*N);
}

/*
 * Input:
 * C[0..n-1][0..m-1]: cost matrix
 *
 * Output:
 *	job[0..n-1] where job[i] is the job of worker i
 *  In case worker i has no job then job[i]>=m
 */
void hungarian_cv(cv::Mat& C, std::vector<int>& job)
{
    double **C1 = (double **) malloc((C.rows+1) * sizeof (double*));

    for(int i = 1; i<= C.rows; i++)
    {
        C1[i] = C.ptr<double>(i-1);
        C1[i]--;
    }

    int* job1 = ivector(1, C.rows);

    hungarian(C1, C.rows, C.cols, job1);

    job.resize(C.rows);

    for(int i = 0; i< C.rows; i++)
    {
        job[i] = job1[i+1] - 1;
    }

    free(C1);
    free_ivector(job1, 1, C.rows);
}