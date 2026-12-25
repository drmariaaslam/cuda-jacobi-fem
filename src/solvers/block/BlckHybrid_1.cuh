////////////////////////////////////////////////////////////////////////////////
//---block Jacobi Kernels         //--- Maria Aslam       27-March,2019
//
////////////////////////////////////////////////////////////////////////////////
#pragma once
#include "cuda_runtime_api.h"
#include "device_launch_parameters.h"
#include "cuda_check.h"
#include <math.h>
#include<iostream>
#include<omp.h>
#include<thrust/device_vector.h>
#include<thrust/host_vector.h>
#include <cooperative_groups.h>


//////////////////////////////////////////////////////////////////////////////////////
//------------------SpMV kernel using CSR formatt------------------
//-----2nd part of Jacobi Hybrid Solver-----------
//////////////////////////////////////////////////////////////////////////////////////
__global__ void SpMV(JacobiStruct js)
{
	unsigned int startID = 0,endID = 0,k = 0, tid = threadIdx.x;
	unsigned int size=js.size,id = threadIdx.x + blockIdx.x*blockDim.x;
	if (id>=js.size)return;
	startID = js.chunk*id ;
	endID = startID+js.chunk;
	if(endID>js.size) endID=js.size;
	double tmp;
	if (id>=size)return;

	for(unsigned int i=startID;i<endID;i++)
	{
		tmp=0.0;
		for (unsigned int j = js.device_rowptr[i]; j < js.device_rowptr[i+1]; j++)
			tmp+= js.device_val[j] * js.device_X[js.device_col[j]];
		js.AX[i]=tmp;
	}
}
///////////////////////////////////////////////////////////////////////////////////////
//-- 1.JacobiWithoutSync-------
///////////////////////////////////////////////////////////////////////////////////////
__global__ void JacobiWithoutSync(JacobiStruct js)
{

	double res,dist,r;
	unsigned int startID = 0,endID = 0, tid = threadIdx.x;
	unsigned int size=js.size,id = threadIdx.x + blockIdx.x*blockDim.x;
	if (id>=js.size)return;
	startID = js.chunk*id ;
	endID = startID+js.chunk;
	if(endID>js.size) endID=js.size;
	dist=res= 0.0;
	for(unsigned int i=startID;i<endID;i++)
	{
		r = js.device_loadVect[i]-js.AX[i];
		js.device_X[i]= js.device_X[i]+js.device_diag[i]*r;
		res+= r*r;
		dist+=js.device_X[i]*js.device_X[i];
	}
	js.g_norm_res_vect[id]=res;
	js.g_norm_dist_vect[id]=dist;
}
////////////////////////////////////////////////////////////////////////////////////////////////////////
//--1. Hybrid_1()-------
//--@input:device_rowptr,device_col,device_val,device_diag,device_loadVect,device_X,device_tempX,y
//--@output:js.error,js.iteration,js.g_norm_res,js.g_norm_dist
//------------------------------------------------------------------------------------------
//..Hybrid kernels:SPMV & JacobiWithoutSync:
//---------------------
////////////////////////////////////////////////////////////////////////////////////////////////////////
void Hybrid_1_1(string fp,JacobiStruct js,unsigned int Block_Count,unsigned int totalNodes, std::vector<unsigned int>row_ptr, std::vector<unsigned int>col_ind, std::vector<double>value_vector, std::vector<double>diag_vect,std::vector<double>load_vect,ofstream& myfile)
{
	double total,total_time,start,end_time,init_time,Jacobi_kerneltime=0.0,SpMVtime=0.0,DtoH,extratime;
	total=start=omp_get_wtime();
	cudaDeviceReset();
	js.size = totalNodes;
	thrust::device_vector<unsigned int>device_row = row_ptr;
	thrust::device_vector<unsigned int>device_col = col_ind;
	thrust::device_vector<double>device_value = value_vector;
	thrust::device_vector<double>device_diag = diag_vect;
	thrust::device_vector<double>device_loadVect = load_vect;
	thrust::device_vector<double>device_X(totalNodes,0.0);
	thrust::device_vector<double>device_AX(totalNodes,0.0);
	js.device_rowptr = thrust::raw_pointer_cast(device_row.data());
	js.device_col = thrust::raw_pointer_cast(device_col.data());
	js.device_val = thrust::raw_pointer_cast(device_value.data());
	js.device_diag = thrust::raw_pointer_cast(device_diag.data());
	js.device_loadVect = thrust::raw_pointer_cast(device_loadVect.data());
	js.device_X = thrust::raw_pointer_cast(device_X.data());
	js.AX=thrust::raw_pointer_cast(device_AX.data());
	int  MaxThreadsPerBlock=1024;
	unsigned int ThreadsPerBlock,Total_Blocks;
	double blocks_rem=0,chk_rem=0;
	if(totalNodes<=MaxThreadsPerBlock)
	{
		ThreadsPerBlock=totalNodes;
		Total_Blocks=js.chunk=1;
	}
	else
	{
		ThreadsPerBlock=MaxThreadsPerBlock;
		blocks_rem=totalNodes/(double)MaxThreadsPerBlock;
		Total_Blocks=ceil(blocks_rem);
		if(Total_Blocks>Block_Count)
		{
			chk_rem=Total_Blocks/(double)Block_Count;
			js.chunk=ceil(chk_rem);
			Total_Blocks=Block_Count;
		}
		else
			js.chunk=1;
	}
	thrust::device_vector<double>device_g_norm_res(ThreadsPerBlock*Total_Blocks,0.0);
	thrust::device_vector<double>device_g_norm_dist(ThreadsPerBlock*Total_Blocks,0.0);
	js.g_norm_res_vect=thrust::raw_pointer_cast(device_g_norm_res.data());
	js.g_norm_dist_vect=thrust::raw_pointer_cast(device_g_norm_dist.data());
	double *h_norm_res=(double*)malloc(ThreadsPerBlock*Total_Blocks*sizeof(double)),*h_norm_dist=(double*)malloc(ThreadsPerBlock*Total_Blocks*sizeof(double));

	//------------------------------------------------------------------------------
	// printf("\n CUDA kernel launch with %d blocks of %d threads ,chunk:%d\n",Total_Blocks, ThreadsPerBlock,js.chunk);
	end_time=omp_get_wtime();
	init_time=end_time-start;
	///////////////////////////////////////////////////////////////////////////////////////////////////
	//----Jacbi Iterative solver code for GPUs-----------------
	/////////////////////////////////////////////////////////////////////////////////////////////////////
	unsigned int k=0;double error,norm_res,norm_dist;
	do{
		norm_res=norm_dist=error=0;
		start=omp_get_wtime();
		SpMV<<<Total_Blocks,ThreadsPerBlock>>>(js);
		checkCudaErrors(cudaDeviceSynchronize());
		end_time=omp_get_wtime();
		SpMVtime+=end_time-start;
		start=omp_get_wtime();
		JacobiWithoutSync<<<Total_Blocks,ThreadsPerBlock>>>(js);
		cudaDeviceSynchronize();
		end_time=omp_get_wtime();
		Jacobi_kerneltime+=end_time-start;
		start=omp_get_wtime();

		cudaMemcpy(h_norm_res,js.g_norm_res_vect,(ThreadsPerBlock*Total_Blocks*sizeof(double)),cudaMemcpyDeviceToHost);
		cudaMemcpy(h_norm_dist,js.g_norm_dist_vect,(ThreadsPerBlock*Total_Blocks*sizeof(double)),cudaMemcpyDeviceToHost);
		end_time=omp_get_wtime();
		DtoH+=end_time-start;
		start=omp_get_wtime();

		for(unsigned int i=0;i<ThreadsPerBlock*Total_Blocks;i++)
		{
			norm_res+=h_norm_res[i];
			norm_dist+=h_norm_dist[i];
		}
		end_time=omp_get_wtime();
		extratime+=end_time-start;
		error=sqrt(norm_res)/sqrt(norm_dist);


		k++;
	}	while (k<TOTAL_ITERATIONS && error>10E-6);
	//printf("\nk:%d norm_res:%f norm_dist:%f error:%e :\n",k,norm_res,norm_dist,error);
	end_time=omp_get_wtime();
	total_time=end_time-total;
	//  printf("GPU  SpMVtime :%f   Jacbo time, :%f   D TO host:%f ,extra time:%f  total time:%f\n", SpMVtime,Jacobi_kerneltime,DtoH,extratime,total_time);
	hfile.open("block/1.Hybrid_1.1.csv", std::ios::app);
	myfile<<","<<ThreadsPerBlock<<","<<Total_Blocks<<","<<js.chunk<<","<<init_time<<","<<SpMVtime<<","<<Jacobi_kerneltime<<",";
	myfile<<DtoH<<","<<extratime<<","<<total_time<<","<<k<<","<<norm_res<<","<<norm_dist<<","<<error;

	hfile << fp << "," <<totalNodes <<","<<ThreadsPerBlock<<","<<Total_Blocks<<","<<js.chunk<<","<<k<<","<<norm_res<<","<<norm_dist;
	hfile<<","<<error<<","<<init_time<<","<<SpMVtime<<","<<Jacobi_kerneltime<<","<<total_time<<endl;
	hfile.close();
}
