////////////////////////////////////////////////////////////////////////////////
//---Cyclic Jacobi Kernels         //--- Maria Aslam       27-March,2019
//
////////////////////////////////////////////////////////////////////////////////
// #pragma once
#include "cuda_runtime_api.h"
#include "device_launch_parameters.h"
#include "cuda_check.h"
#include <math.h>
#include<iostream>
#include<omp.h>
#include<thrust/device_vector.h>
#include<thrust/host_vector.h>
#include <cooperative_groups.h>
using namespace cooperative_groups;
using cooperative_groups::grid_group;
using cooperative_groups::thread_block;
///////////////////////////////////////////////////////////////////////////////////////
//-- 1. Jacobi Solver kernel code for device-------
///////////////////////////////////////////////////////////////////////////////////////
// __device__ float normR,normX;
__global__ void JacobiCooprativBSolver(JacobiStruct js)
{
	__shared__ double error;
	grid_group grid=this_grid();
	thread_block cta=this_thread_block();
	extern __shared__ double buffer[];
	double *s_norm_dist = &buffer[0];
	double *s_norm_res = &buffer[blockDim.x ];
	double res,dist,r,tmp;
	unsigned int startID=0,endID=0,k = 0, tid = threadIdx.x;
	unsigned int size=js.size,id = threadIdx.x + blockIdx.x*blockDim.x;
	if (id>=js.size)return;
	startID = js.chunk*id ;
	endID = startID+js.chunk;
	if(endID>js.size) endID=js.size;
	error = 0.0;
	do
	{
		dist=res= 0.0;
		if (!(*js.sync_flag))
		{
			*js.g_norm_dist  = *js.g_norm_res = 0.0;
			*js.sync_flag = true;
		}
		for(unsigned int i=startID;i<endID;i++)
		{
			tmp=0.0;
			for (unsigned int j = js.device_rowptr[i]; j < js.device_rowptr[i+1]; j++)
				tmp += js.device_val[j] * js.device_X[js.device_col[j]];
			r = js.device_loadVect[i]-tmp;
			js.device_tempX[i]= js.device_X[i]+js.device_diag[i]*r;
			res+= r*r;
			dist+=js.device_tempX[i]*js.device_tempX[i];
		}
		s_norm_res[tid]=res;s_norm_dist[tid]=dist;
		cta.sync();
		//----do reduction in shared memory-----------------
		for (unsigned int s = 1; s < blockDim.x; s *= 2)
		{
			if (tid % (s * 2) == 0 && (tid + s < blockDim.x))
			{
				s_norm_dist[tid] += s_norm_dist[tid + s];
				s_norm_res[tid] += s_norm_res[tid + s];
			}
			cta.sync();
		}
		if (tid == 0)
		{
			atomicAdd(js.g_norm_res,s_norm_res[0]);
			atomicAdd(js.g_norm_dist, s_norm_dist[0]);
		}
		grid.sync();
		for(unsigned int i=startID;i<=endID-1;i++)
			js.device_X[i] = js.device_tempX[i];
		if(tid == 0)
		{
			error = (float)*js.g_norm_res / (float)*js.g_norm_dist;
			error = sqrt(error);
		}
		grid.sync();
		if (*js.sync_flag) *js.sync_flag = false;
		k++;
	}while (k<TOTAL_ITERATIONS && error>10E-6);
	if (id == 0)
	{
		*js.error=error;
		*js.Iteration=k;
		//	printf("\n\n(%d) Iteration:%d,{%d,%d} g_norm_res :%e, g_norm_dist:%e,--->error:%e \n",(gridDim.x*blockDim.x),k, blockIdx.x, tid,*js.g_norm_res,*js.g_norm_dist, error);
	}
}

////////////////////////////////////////////////////////////////////////////////////////////////////////
//--8. Hybrid_5()-------
//--@input:device_rowptr,device_col,device_val,device_diag,device_loadVect,device_X,device_tempX,y
//--@output:js.error,js.iteration,js.g_norm_res,js.g_norm_dist
//------------------------------------------------------------------------------------------
//..Hybrid kernels:SPMV & CyclicJacobiWithoutSync:
//---------------------
////////////////////////////////////////////////////////////////////////////////////////////////////////
void FullGpuButterfly(string fp,JacobiStruct js,unsigned int Block_Count,unsigned int totalNodes, std::vector<unsigned int>row_ptr, std::vector<unsigned int>col_ind, std::vector<double>value_vector, std::vector<double>diag_vect,std::vector<double>load_vect,ofstream& myfile)
{
	double total,total_time,start,end_time,init_time,Jacobi_kerneltime=0.0,DtoH;
	total=start=omp_get_wtime();
	cudaDeviceReset();
	js.size = totalNodes;
	cudaMalloc((void**)&js.g_norm_res, sizeof(double));
	cudaMalloc((void**)&js.g_norm_dist, sizeof(double));
	cudaMalloc((void**)&js.error, sizeof(double));
	cudaMalloc((void**)&js.chunk, sizeof(unsigned int));
	cudaMalloc((void**)&js.Iteration, sizeof(unsigned int));
	cudaMalloc((void**)&js.sync_flag, sizeof(bool));
	bool flag = false;
	cudaMemcpy(js.sync_flag,&flag, sizeof(bool),cudaMemcpyHostToDevice);

	thrust::device_vector<unsigned int>device_row = row_ptr;
	thrust::device_vector<unsigned int>device_col = col_ind;
	thrust::device_vector<double>device_value = value_vector;
	thrust::device_vector<double>device_diag = diag_vect;
	thrust::device_vector<double>device_loadVect = load_vect;
	thrust::device_vector<double>device_X(totalNodes,0.0);
	thrust::device_vector<double>device_tempX(totalNodes,0.0);
	thrust::device_vector<double>device_AX(totalNodes,0.0);
	js.device_rowptr = thrust::raw_pointer_cast(device_row.data());
	js.device_col = thrust::raw_pointer_cast(device_col.data());
	js.device_val = thrust::raw_pointer_cast(device_value.data());
	js.device_diag = thrust::raw_pointer_cast(device_diag.data());
	js.device_loadVect = thrust::raw_pointer_cast(device_loadVect.data());
	js.device_X = thrust::raw_pointer_cast(device_X.data());
	js.device_tempX = thrust::raw_pointer_cast(device_tempX.data());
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
	dim3 dimBlock(ThreadsPerBlock,1,1),dimGrid(Total_Blocks,1,1);
	int sMemSize =3*sizeof(double)*ThreadsPerBlock;
	void *kernelArgs[] = {(void*)&js};
	//------------------------------------------------------------------------------
	//printf("\n CUDA kernel launch with %d blocks of %d threads ,chunk:%d\n",Total_Blocks, ThreadsPerBlock,js.chunk);
	end_time=omp_get_wtime();
	init_time=end_time-start;
	///////////////////////////////////////////////////////////////////////////////////////////////////
	//----Jacbi Iterative solver code for GPUs-----------------
	/////////////////////////////////////////////////////////////////////////////////////////////////////
	unsigned int *k;double *error,*norm_res,*norm_dist;
	norm_res= (double*)malloc(sizeof(double));
	norm_dist= (double*)malloc(sizeof(double));
	error= (double*)malloc(sizeof(double));
	k= (unsigned int*)malloc(sizeof(unsigned int));
	start=omp_get_wtime();
	checkCudaErrors(cudaLaunchCooperativeKernel((void*)JacobiCooprativBSolver,dimGrid,dimBlock,kernelArgs,sMemSize,NULL))	;
	checkCudaErrors(cudaDeviceSynchronize());
	end_time=omp_get_wtime();
	Jacobi_kerneltime=end_time-start;
	start=omp_get_wtime();
	cudaMemcpy(error,js.error, sizeof(double), cudaMemcpyDeviceToHost);
	cudaMemcpy(norm_res,js.g_norm_res, sizeof(double), cudaMemcpyDeviceToHost);
	cudaMemcpy(norm_dist,js.g_norm_dist, sizeof(double), cudaMemcpyDeviceToHost);
	cudaMemcpy(k,js.Iteration, sizeof(unsigned int), cudaMemcpyDeviceToHost);    end_time=omp_get_wtime();
	end_time=omp_get_wtime();
	DtoH=end_time-start;

	//printf(" GPU    Jacobi time, :%f   D TO host:%f \n",Jacobi_kerneltime,DtoH);
	printf("\nk:%d norm_res:%f norm_dist:%f error:%e :\n",*k,*norm_res,*norm_dist,*error);
	end_time=omp_get_wtime();
	total_time=end_time-total;
	hfile.open("block/7.Full_Gpu1Butterfly.csv", std::ios::app);
	hfile << fp << "," <<totalNodes <<","<<ThreadsPerBlock<<","<<Total_Blocks<<","<<js.chunk<<","<<init_time<<","<<"x"<<",";
	hfile<<Jacobi_kerneltime<<","<<DtoH<<","<<"x"<<","<<total_time<<","<<*k<<","<<*norm_dist<<","<<*norm_res<<","<<*error<<endl;
	hfile.close();
	myfile <<","<<ThreadsPerBlock<<","<<Total_Blocks<<","<<js.chunk<<","<<init_time<<","<<"x"<<","<<Jacobi_kerneltime<<","<<DtoH;
	myfile<<","<<"x"<<","<<total_time<<","<<*k<<","<<*norm_dist<<","<<*norm_res<<","<<*error;

}
//======================================================================================================================
///////////////////////////////////////////////////////////////////////////////////////
//-- 1. Jacobi Solver kernel code for device-------
///////////////////////////////////////////////////////////////////////////////////////
__global__ void JacobiCooprativABSolver(JacobiStruct js)
{
	__shared__ double error;
	__shared__  double norm_res_blk,norm_dist_blk;
	grid_group grid=this_grid();
	thread_block cta=this_thread_block();
	double res,dist,r,tmp;
	unsigned int startID = 0,endID = 0,k = 0, tid = threadIdx.x;
	unsigned int size=js.size,id = threadIdx.x + blockIdx.x*blockDim.x;
	if (id>=js.size)return;
	startID = js.chunk*id ;
	endID = startID+js.chunk;
	if(endID>js.size) endID=js.size;
	error = 0.0;
	do
	{
		dist=res= 0.0;
		if (!(*js.sync_flag))
		{
			*js.g_norm_res = *js.g_norm_dist= norm_res_blk = norm_dist_blk= 0.0;
			*js.sync_flag = true;
		}
		for(unsigned int i=startID;i<endID;i++)     	  {
			tmp=0.0;
			for (unsigned int j = js.device_rowptr[i]; j < js.device_rowptr[i+1]; j++)
				tmp += js.device_val[j] * js.device_X[js.device_col[j]];
			r = js.device_loadVect[i]-tmp;
			js.device_tempX[i]= js.device_X[i]+js.device_diag[i]*r;
			res+= r*r;
			dist+=js.device_tempX[i]*js.device_tempX[i];
		}
		//----do reduction in shared memory-----------------

		atomicAdd_block(&norm_res_blk,res);
		atomicAdd_block(&norm_dist_blk,dist);
		__syncthreads();
		if (tid == 0)
		{
			atomicAdd(js.g_norm_res,norm_res_blk);
			atomicAdd(js.g_norm_dist,norm_dist_blk);
		}
		grid.sync();
		for(unsigned int i=startID;i<endID;i++)
			js.device_X[i] = js.device_tempX[i];
		if(tid == 0)
		{
			error = (float)*js.g_norm_res / (float)*js.g_norm_dist;
			error = sqrt(error);
		}
		grid.sync();
		if (*js.sync_flag) *js.sync_flag = false;
		k++;
	}while (k<TOTAL_ITERATIONS && error>10E-6);
	if (id == 0)
	{
		*js.error=error;
		*js.Iteration=k;
		//printf("\n\n(%d) Iteration:%d,{%d,%d} g_norm_res :%e, g_norm_dist:%e,--->error:%e \n",(gridDim.x*blockDim.x),k, blockIdx.x, tid,*js.g_norm_res,*js.g_norm_dist, error);
	}
}

////////////////////////////////////////////////////////////////////////////////////////////////////////
//--8. Hybrid_5()-------
//--@input:device_rowptr,device_col,device_val,device_diag,device_loadVect,device_X,device_tempX,y
//--@output:js.error,js.iteration,js.g_norm_res,js.g_norm_dist
//------------------------------------------------------------------------------------------
//..Hybrid kernels:SPMV & CyclicJacobiWithoutSync:
//---------------------
////////////////////////////////////////////////////////////////////////////////////////////////////////
void FullGpuAddBlock(string fp,JacobiStruct js,unsigned int Block_Count,unsigned int totalNodes, std::vector<unsigned int>row_ptr, std::vector<unsigned int>col_ind, std::vector<double>value_vector, std::vector<double>diag_vect,std::vector<double>load_vect,ofstream& myfile)
{
	double total,total_time,start,end_time,init_time,Jacobi_kerneltime=0.0,DtoH;
	total=start=omp_get_wtime();
	cudaDeviceReset();
	js.size = totalNodes;
	cudaMalloc((void**)&js.g_norm_res, sizeof(double));
	cudaMalloc((void**)&js.g_norm_dist, sizeof(double));
	cudaMalloc((void**)&js.error, sizeof(double));
	cudaMalloc((void**)&js.chunk, sizeof(unsigned int));
	cudaMalloc((void**)&js.Iteration, sizeof(unsigned int));
	cudaMalloc((void**)&js.sync_flag, sizeof(bool));
	bool flag = false;
	cudaMemcpy(js.sync_flag,&flag, sizeof(bool),cudaMemcpyHostToDevice);

	thrust::device_vector<unsigned int>device_row = row_ptr;
	thrust::device_vector<unsigned int>device_col = col_ind;
	thrust::device_vector<double>device_value = value_vector;
	thrust::device_vector<double>device_diag = diag_vect;
	thrust::device_vector<double>device_loadVect = load_vect;
	thrust::device_vector<double>device_X(totalNodes,0.0);
	thrust::device_vector<double>device_tempX(totalNodes,0.0);
	thrust::device_vector<double>device_AX(totalNodes,0.0);
	js.device_rowptr = thrust::raw_pointer_cast(device_row.data());
	js.device_col = thrust::raw_pointer_cast(device_col.data());
	js.device_val = thrust::raw_pointer_cast(device_value.data());
	js.device_diag = thrust::raw_pointer_cast(device_diag.data());
	js.device_loadVect = thrust::raw_pointer_cast(device_loadVect.data());
	js.device_X = thrust::raw_pointer_cast(device_X.data());
	js.device_tempX = thrust::raw_pointer_cast(device_tempX.data());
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
	dim3 dimBlock(ThreadsPerBlock,1,1),dimGrid(Total_Blocks,1,1);
	int sMemSize =3*sizeof(double)*ThreadsPerBlock;
	void *kernelArgs[] = {(void*)&js};
	//------------------------------------------------------------------------------
	// printf("\n CUDA kernel launch with %d blocks of %d threads ,chunk:%d\n",Total_Blocks, ThreadsPerBlock,js.chunk);
	end_time=omp_get_wtime();
	init_time=end_time-start;
	///////////////////////////////////////////////////////////////////////////////////////////////////
	//----Jacbi Iterative solver code for GPUs-----------------
	/////////////////////////////////////////////////////////////////////////////////////////////////////
	unsigned int *k;double *error,*norm_res,*norm_dist;
	norm_res= (double*)malloc(sizeof(double));
	norm_dist= (double*)malloc(sizeof(double));
	error= (double*)malloc(sizeof(double));
	k= (unsigned int*)malloc(sizeof(unsigned int));
	start=omp_get_wtime();
	checkCudaErrors(cudaLaunchCooperativeKernel((void*)JacobiCooprativABSolver,dimGrid,dimBlock,kernelArgs,sMemSize,NULL))	;
	checkCudaErrors(cudaDeviceSynchronize());
	end_time=omp_get_wtime();
	Jacobi_kerneltime=end_time-start;
	start=omp_get_wtime();
	cudaMemcpy(error,js.error, sizeof(double), cudaMemcpyDeviceToHost);
	cudaMemcpy(norm_res,js.g_norm_res, sizeof(double), cudaMemcpyDeviceToHost);
	cudaMemcpy(norm_dist,js.g_norm_dist, sizeof(double), cudaMemcpyDeviceToHost);
	cudaMemcpy(k,js.Iteration, sizeof(unsigned int), cudaMemcpyDeviceToHost);    end_time=omp_get_wtime();
	end_time=omp_get_wtime();
	DtoH=end_time-start;

	//  printf(" GPU    Jacbo time, :%f   D TO host:%f \n",Jacobi_kerneltime,DtoH);
	printf("\nk:%d norm_res:%f norm_dist:%f error:%e :\n",*k,*norm_res,*norm_dist,*error);
	end_time=omp_get_wtime();
	total_time=end_time-total;
	hfile.open("block/8.Full_Gpu1AABlock.csv", std::ios::app);
	hfile << fp << "," <<totalNodes <<","<<ThreadsPerBlock<<","<<Total_Blocks<<","<<js.chunk<<","<<init_time<<","<<"x"<<","<<Jacobi_kerneltime;
	hfile<<","<<DtoH<<","<<"x"<<","<<total_time<<","<<*k<<","<<*norm_dist<<","<<*norm_res<<","<<*error<<endl;
	hfile.close();
	myfile <<","<<ThreadsPerBlock<<","<<Total_Blocks<<","<<js.chunk<<","<<init_time<<","<<"x"<<","<<Jacobi_kerneltime<<","<<DtoH<<",";
	myfile<<"x"<<","<<total_time<<","<<*k<<","<<*norm_dist<<","<<*norm_res<<","<<*error;

}
///////////////////////////////////////////////////////////////////////////////////////
//-- 1. Jacobi Solver kernel code for device-------
///////////////////////////////////////////////////////////////////////////////////////
__global__ void JacobiCooprativGALSolver(JacobiStruct js)
{
	__shared__ double error;
	grid_group grid=this_grid();
	thread_block cta=this_thread_block();
	double res,dist,r,tmp;
	unsigned int startID = 0,endID = 0,k = 0, tid = threadIdx.x;
	unsigned int size=js.size,id = threadIdx.x + blockIdx.x*blockDim.x;
	if (id>=js.size)return;
	startID = js.chunk*id ;
	endID = startID+js.chunk;
	if(endID>js.size) endID=js.size;
	error = 0.0;
	do
	{
		dist=res= 0.0;
		if (!(*js.sync_flag))
		{
			*js.g_norm_dist  = *js.g_norm_res = 0.0;
			*js.sync_flag = true;
		}
		for(unsigned int i=startID;i<endID;i++)    {
			tmp=0.0;
			for (unsigned int j = js.device_rowptr[i]; j < js.device_rowptr[i+1]; j++)
				tmp += js.device_val[j] * js.device_X[js.device_col[j]];
			r = js.device_loadVect[i]-tmp;
			js.device_tempX[i]= js.device_X[i]+js.device_diag[i]*r;
			res+= r*r;
			dist+=js.device_tempX[i]*js.device_tempX[i];
		}
		//----do reduction in shared memory-----------------
		atomicAdd(js.g_norm_res,res);
		atomicAdd(js.g_norm_dist,dist);
		grid.sync();
		for(unsigned int i=startID;i<=endID-1;i++)
			js.device_X[i] = js.device_tempX[i];
		if(tid == 0)
		{
			error = (float)*js.g_norm_res / (float)*js.g_norm_dist;
			error = sqrt(error);
		}
		grid.sync();
		if (*js.sync_flag) *js.sync_flag = false;
		k++;
	}while (k<TOTAL_ITERATIONS && error>10E-6);
	if (id == 0)
	{
		*js.error=error;
		*js.Iteration=k;
		printf("\n\n(%d) Iteration:%d,{%d,%d} g_norm_res :%e, g_norm_dist:%e,--->error:%e \n",(gridDim.x*blockDim.x),k, blockIdx.x, tid,*js.g_norm_res,*js.g_norm_dist, error);

	}
}
//======================================================================================================
////////////////////////////////////////////////////////////////////////////////////////////////////////
//--8. Hybrid_5()-------
//--@input:device_rowptr,device_col,device_val,device_diag,device_loadVect,device_X,device_tempX,y
//--@output:js.error,js.iteration,js.g_norm_res,js.g_norm_dist
//------------------------------------------------------------------------------------------
//..Hybrid kernels:SPMV & CyclicJacobiWithoutSync:
//---------------------
////////////////////////////////////////////////////////////////////////////////////////////////////////
void FullGpuGAddlocl(string fp,JacobiStruct js,unsigned int Block_Count,unsigned int totalNodes, std::vector<unsigned int>row_ptr, std::vector<unsigned int>col_ind, std::vector<double>value_vector, std::vector<double>diag_vect,std::vector<double>load_vect,ofstream& myfile)
{
	double total,total_time,start,end_time,init_time,Jacobi_kerneltime=0.0,DtoH;
	total=start=omp_get_wtime();
	cudaDeviceReset();
	js.size = totalNodes;
	cudaMalloc((void**)&js.g_norm_res, sizeof(double));
	cudaMalloc((void**)&js.g_norm_dist, sizeof(double));
	cudaMalloc((void**)&js.error, sizeof(double));
	cudaMalloc((void**)&js.chunk, sizeof(unsigned int));
	cudaMalloc((void**)&js.Iteration, sizeof(unsigned int));
	cudaMalloc((void**)&js.sync_flag, sizeof(bool));
	bool flag = false;
	cudaMemcpy(js.sync_flag,&flag, sizeof(bool),cudaMemcpyHostToDevice);

	thrust::device_vector<unsigned int>device_row = row_ptr;
	thrust::device_vector<unsigned int>device_col = col_ind;
	thrust::device_vector<double>device_value = value_vector;
	thrust::device_vector<double>device_diag = diag_vect;
	thrust::device_vector<double>device_loadVect = load_vect;
	thrust::device_vector<double>device_X(totalNodes,0.0);
	thrust::device_vector<double>device_tempX(totalNodes,0.0);
	thrust::device_vector<double>device_AX(totalNodes,0.0);
	js.device_rowptr = thrust::raw_pointer_cast(device_row.data());
	js.device_col = thrust::raw_pointer_cast(device_col.data());
	js.device_val = thrust::raw_pointer_cast(device_value.data());
	js.device_diag = thrust::raw_pointer_cast(device_diag.data());
	js.device_loadVect = thrust::raw_pointer_cast(device_loadVect.data());
	js.device_X = thrust::raw_pointer_cast(device_X.data());
	js.device_tempX = thrust::raw_pointer_cast(device_tempX.data());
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
	dim3 dimBlock(ThreadsPerBlock,1,1),dimGrid(Total_Blocks,1,1);
	int sMemSize =3*sizeof(double)*ThreadsPerBlock;
	void *kernelArgs[] = {(void*)&js};
	//------------------------------------------------------------------------------
	// printf("\n CUDA kernel launch with %d blocks of %d threads ,chunk:%d\n",Total_Blocks, ThreadsPerBlock,js.chunk);
	end_time=omp_get_wtime();
	init_time=end_time-start;
	///////////////////////////////////////////////////////////////////////////////////////////////////
	//----Jacbi Iterative solver code for GPUs-----------------
	/////////////////////////////////////////////////////////////////////////////////////////////////////
	unsigned int *k;double *error,*norm_res,*norm_dist;
	norm_res= (double*)malloc(sizeof(double));
	norm_dist= (double*)malloc(sizeof(double));
	error= (double*)malloc(sizeof(double));
	k= (unsigned int*)malloc(sizeof(unsigned int));
	start=omp_get_wtime();
	checkCudaErrors(cudaLaunchCooperativeKernel((void*)JacobiCooprativGALSolver,dimGrid,dimBlock,kernelArgs,sMemSize,NULL))	;
	checkCudaErrors(cudaDeviceSynchronize());
	end_time=omp_get_wtime();
	Jacobi_kerneltime=end_time-start;
	start=omp_get_wtime();
	cudaMemcpy(error,js.error, sizeof(double), cudaMemcpyDeviceToHost);
	cudaMemcpy(norm_res,js.g_norm_res, sizeof(double), cudaMemcpyDeviceToHost);
	cudaMemcpy(norm_dist,js.g_norm_dist, sizeof(double), cudaMemcpyDeviceToHost);
	cudaMemcpy(k,js.Iteration, sizeof(unsigned int), cudaMemcpyDeviceToHost);    end_time=omp_get_wtime();
	end_time=omp_get_wtime();
	DtoH=end_time-start;

	//printf(" GPU    Jacbo time, :%f   D TO host:%f \n",Jacobi_kerneltime,DtoH);
	//printf("\nk:%d norm_res:%f norm_dist:%f error:%e :\n",*k,*norm_res,*norm_dist,*error);
	end_time=omp_get_wtime();
	total_time=end_time-total;
	hfile.open("block/9.Full_Gpu1GAlocal.csv", std::ios::app);
	hfile << fp << "," <<totalNodes <<","<<ThreadsPerBlock<<","<<Total_Blocks<<","<<js.chunk<<","<<init_time<<","<<"x"<<",";
	hfile<<Jacobi_kerneltime<<","<<DtoH<<","<<"x"<<","<<total_time<<","<<*k<<","<<*norm_dist<<","<<*norm_res<<","<<*error<<endl;
	hfile.close();
	myfile <<","<<ThreadsPerBlock<<","<<Total_Blocks<<","<<js.chunk<<","<<init_time<<","<<"x"<<","<<Jacobi_kerneltime<<","<<DtoH;
	myfile<<","<<"x"<<","<<total_time<<","<<*k<<","<<*norm_dist<<","<<*norm_res<<","<<*error;
}
