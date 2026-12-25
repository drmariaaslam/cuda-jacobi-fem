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
// #include"Hybrid_1.cuh"
__global__ void SpMV3(JacobiStruct js)
{
	unsigned int size=js.size, id = threadIdx.x + blockIdx.x*blockDim.x;
	double tmp;
	if (id>=size)return;
	*js.g_norm_res=*js.g_norm_dist= 0;
		tmp=0.0;
		for (unsigned int j = js.device_rowptr[id]; j < js.device_rowptr[id+1]; j++)
			tmp+= js.device_val[j] * js.device_X[js.device_col[j]];
		js.AX[id]=tmp;
}
///////////////////////////////////////////////////////////////////////////////////////
//-- 1. CyclicJacobiWithoutSync-------
///////////////////////////////////////////////////////////////////////////////////////
__global__ void CyclicJacobiGlobalAtomicAdd(JacobiStruct js)
{
	extern __shared__ double buffer[];
	double *s_norm_dist = &buffer[0];
	double *s_norm_res = &buffer[blockDim.x ];
	double r;
	unsigned int  tid = threadIdx.x;
	unsigned int size=js.size,id = threadIdx.x + blockIdx.x*blockDim.x;
	if (id<size)
	{
	r = js.device_loadVect[id]-js.AX[id];
	js.device_X[id]= js.device_X[id]+js.device_diag[id]*r;
	s_norm_res[tid]=r*r;
	s_norm_dist[tid]=js.device_X[id]*js.device_X[id];
	__syncthreads();
	//----do reduction in shared memory-----------------
	for (unsigned int s = 1; s < blockDim.x; s *= 2)
	{
		if (tid % (s * 2) == 0 && (tid + s < blockDim.x))
		{
			s_norm_dist[tid] += s_norm_dist[tid + s];
			s_norm_res[tid] += s_norm_res[tid + s];
		}
		__syncthreads();
	}
	if (tid == 0)
	{
		atomicAdd(js.g_norm_res,s_norm_res[0]);
		atomicAdd(js.g_norm_dist,s_norm_dist[0]);
	}
}
else
{
	s_norm_res[tid]=0;
	s_norm_dist[tid]=0;
}
}

////////////////////////////////////////////////////////////////////////////////////////////////////////
//--2. Hybrid_2()-------
//--@input:device_rowptr,device_col,device_val,device_diag,device_loadVect,device_X,device_tempX,y
//--@output:js.error,js.iteration,js.g_norm_res,js.g_norm_dist
//------------------------------------------------------------------------------------------
//..Hybrid kernels:SPMV & CyclicJacobiWithoutSync:
//---------------------
////////////////////////////////////////////////////////////////////////////////////////////////////////
void Hybrid_3(string fp,JacobiStruct js,unsigned int Block_Count,unsigned int totalNodes, std::vector<unsigned int>row_ptr, std::vector<unsigned int>col_ind, std::vector<double>value_vector, std::vector<double>diag_vect,std::vector<double>load_vect,ofstream& myfile)
{
	double total,total_time,start,end_time,init_time,Jacobi_kerneltime=0.0,SpMVtime=0.0,DtoH;
	total=start=omp_get_wtime();
	cudaDeviceReset();
	js.size = totalNodes;
	cudaMalloc((void**)&js.g_norm_res, sizeof(double));
	cudaMalloc((void**)&js.g_norm_dist, sizeof(double));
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
	int  MaxThreadsPerBlock=128;
	unsigned int ThreadsPerBlock,Total_Blocks;
	double blocks_rem=0;
	if(totalNodes<=MaxThreadsPerBlock )
	{
		ThreadsPerBlock=totalNodes;
		Total_Blocks=js.chunk=1;
	}
	else
	{
		ThreadsPerBlock=MaxThreadsPerBlock;
		blocks_rem=totalNodes/(double)MaxThreadsPerBlock;
		Total_Blocks=ceil(blocks_rem);
			js.chunk=1;
	}

	int sMemSize=3*sizeof(double)*ThreadsPerBlock;
	//------------------------------------------------------------------------------
	//  printf("\n CUDA kernel launch with %d blocks of %d threads ,chunk:%d\n",Total_Blocks, ThreadsPerBlock,js.chunk);
	end_time=omp_get_wtime();
	init_time=end_time-start;
	///////////////////////////////////////////////////////////////////////////////////////////////////
	//----Jacbi Iterative solver code for GPUs-----------------
	/////////////////////////////////////////////////////////////////////////////////////////////////////
	unsigned int k=0;double error,*norm_res,*norm_dist;

	norm_res= (double*)malloc(sizeof(double));
	norm_dist= (double*)malloc(sizeof(double));
	do{
		error=0;
		start=omp_get_wtime();
		SpMV3<<<Total_Blocks,ThreadsPerBlock>>>(js);
		checkCudaErrors(cudaDeviceSynchronize());
		end_time=omp_get_wtime();
		SpMVtime+=end_time-start;
		start=omp_get_wtime();
		CyclicJacobiGlobalAtomicAdd<<<Total_Blocks,ThreadsPerBlock,sMemSize>>>(js);
		checkCudaErrors(cudaDeviceSynchronize());
		end_time=omp_get_wtime();
		Jacobi_kerneltime+=end_time-start;
		start=omp_get_wtime();
		cudaMemcpy(norm_res,js.g_norm_res, sizeof(double), cudaMemcpyDeviceToHost);
		cudaMemcpy(norm_dist,js.g_norm_dist, sizeof(double), cudaMemcpyDeviceToHost);
		end_time=omp_get_wtime();
		DtoH+=end_time-start;
		error=sqrt(*norm_res)/sqrt(*norm_dist);
	//	 printf("\nk:%d norm_res:%f norm_dist:%f error:%e :\n",k,*norm_res,*norm_dist,error);

		k++;
	}	while (k<TOTAL_ITERATIONS && error>10E-6);
	printf("\nk:%d norm_res:%f norm_dist:%f error:%e :\n",k,*norm_res,*norm_dist,error);
	end_time=omp_get_wtime();
	total_time=end_time-total;
	//  printf("Hybrid_3 GPU  SpMVtime :%f   Jacbo time, :%f   D TO host:%f ,extra time:%f total_time:%f\n", SpMVtime,Jacobi_kerneltime,DtoH,extratime,total_time);
	hfile.open("results/4.Hybrid_3_nochunk.csv", std::ios::app);
	hfile<< fp << "," <<ThreadsPerBlock<<","<<Total_Blocks<<","<<js.chunk<<","<<init_time<<","<<SpMVtime<<","<<Jacobi_kerneltime<<","<<DtoH<<","<<"x"<<","<<total_time;
	hfile<<","<<k<<","<<*norm_res<<","<<*norm_dist<<","<<error<<endl;
	hfile.close();
	myfile<< "," <<ThreadsPerBlock<<","<<Total_Blocks<<","<<js.chunk<<","<<init_time<<","<<SpMVtime<<","<<Jacobi_kerneltime<<","<<DtoH<<","<<"x"<<","<<total_time;
	myfile<<","<<k<<","<<*norm_res<<","<<*norm_dist<<","<<error;

}
///////////////////////////////////////////////////////////////////////////////////////
//-- 1. CyclicJacobiWithoutSync-------
///////////////////////////////////////////////////////////////////////////////////////
__global__ void CyclicJacobiGlobalAddWithoutButterfly(JacobiStruct js)
{
	__shared__  double norm_res_blk,norm_dist_blk;
	double r;
	unsigned int size=js.size,id = threadIdx.x + blockIdx.x*blockDim.x;
	if (id<size)
{
  	 norm_res_blk = norm_dist_blk= 0.0;
		r = js.device_loadVect[id]-js.AX[id];
		js.device_X[id]= js.device_X[id]+js.device_diag[id]*r;
	atomicAdd_block(&norm_res_blk, r*r);
	atomicAdd_block(&norm_dist_blk,js.device_X[id]*js.device_X[id]);
	__syncthreads();
	if (threadIdx.x == 0)
	{
		atomicAdd(js.g_norm_res,norm_res_blk);
		atomicAdd(js.g_norm_dist,norm_dist_blk);
	}
}
else
{
 norm_res_blk = norm_dist_blk= 0.0;
}

}

////////////////////////////////////////////////////////////////////////////////////////////////////////
//--3. Hybrid_3.1()-------
//--@input:device_rowptr,device_col,device_val,device_diag,device_loadVect,device_X,device_tempX,y
//--@output:js.error,js.iteration,js.g_norm_res,js.g_norm_dist
//------------------------------------------------------------------------------------------
//..Hybrid kernels:SPMV & CyclicJacobiWithoutSync:
//---------------------
////////////////////////////////////////////////////////////////////////////////////////////////////////
void Hybrid_3_1(string fp,JacobiStruct js,unsigned int Block_Count,unsigned int totalNodes, std::vector<unsigned int>row_ptr, std::vector<unsigned int>col_ind, std::vector<double>value_vector, std::vector<double>diag_vect,std::vector<double>load_vect,ofstream& myfile)
{
	double total,total_time,start,end_time,init_time,Jacobi_kerneltime=0.0,SpMVtime=0.0,DtoH;
	total=start=omp_get_wtime();
	cudaDeviceReset();
	js.size = totalNodes;
	cudaMalloc((void**)&js.g_norm_res, sizeof(double));
	cudaMalloc((void**)&js.g_norm_dist, sizeof(double));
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
	double blocks_rem=0;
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
		js.chunk=1;
	}
	int sMemSize=3*sizeof(double)*ThreadsPerBlock;
	//------------------------------------------------------------------------------
	// printf("\n CUDA kernel launch with %d blocks of %d threads ,chunk:%d\n",Total_Blocks, ThreadsPerBlock,js.chunk);
	end_time=omp_get_wtime();
	init_time=end_time-start;
	///////////////////////////////////////////////////////////////////////////////////////////////////
	//----Jacbi Iterative solver code for GPUs-----------------
	/////////////////////////////////////////////////////////////////////////////////////////////////////
	unsigned int k=0;double error,*norm_res,*norm_dist;
	norm_res= (double*)malloc(sizeof(double));
	norm_dist= (double*)malloc(sizeof(double));
	do{
		error=0;
		start=omp_get_wtime();
		SpMV3<<<Total_Blocks,ThreadsPerBlock>>>(js);
		checkCudaErrors(cudaDeviceSynchronize());
		end_time=omp_get_wtime();
		SpMVtime+=end_time-start;
		start=omp_get_wtime();
		CyclicJacobiGlobalAddWithoutButterfly<<<Total_Blocks,ThreadsPerBlock>>>(js);
		checkCudaErrors(cudaDeviceSynchronize());
		end_time=omp_get_wtime();
		Jacobi_kerneltime+=end_time-start;
		start=omp_get_wtime();
		cudaMemcpy(norm_res,js.g_norm_res, sizeof(double), cudaMemcpyDeviceToHost);
		cudaMemcpy(norm_dist,js.g_norm_dist, sizeof(double), cudaMemcpyDeviceToHost);
		end_time=omp_get_wtime();
		DtoH+=end_time-start;

		error=sqrt(*norm_res)/sqrt(*norm_dist);


		k++;
	}	while (k<TOTAL_ITERATIONS && error>10E-6);
	printf("\nk:%d norm_res:%f norm_dist:%f error:%e :\n",k,*norm_res,*norm_dist,error);
	end_time=omp_get_wtime();
	total_time=end_time-total;
	//printf("Hybrid_3.1 GPU  SpMVtime :%f   Jacbo time, :%f   D TO host:%f ,extra time:%f total_time:%f\n", SpMVtime,Jacobi_kerneltime,DtoH,extratime,total_time);
	hfile.open("results/5.Hybrid_3.1_nochunk.csv", std::ios::app);
	hfile<< fp << "," <<ThreadsPerBlock<<","<<Total_Blocks<<","<<js.chunk<<","<<init_time<<","<<SpMVtime<<","<<Jacobi_kerneltime<<","<<DtoH<<","<<"x"<<","<<total_time;
	hfile<<","<<k<<","<<*norm_res<<","<<*norm_dist<<","<<error<<endl;
	hfile.close();
	myfile<< "," <<ThreadsPerBlock<<","<<Total_Blocks<<","<<js.chunk<<","<<init_time<<","<<SpMVtime<<","<<Jacobi_kerneltime<<","<<DtoH<<","<<"x"<<","<<total_time<<",";
	myfile<<k<<","<<*norm_res<<","<<*norm_dist<<","<<error;

}

///////////////////////////////////////////////////////////////////////////////////////
//-- 1. CyclicJacobiWithoutSync-------
///////////////////////////////////////////////////////////////////////////////////////
__global__ void CyclicJacobiGlobalAddLocalNorms(JacobiStruct js)
{

	double r;
	unsigned int size=js.size,id = threadIdx.x + blockIdx.x*blockDim.x;
	if (id>=size)return;
		r = js.device_loadVect[id]-js.AX[id];
		js.device_X[id]= js.device_X[id]+js.device_diag[id]*r;
	atomicAdd(js.g_norm_res,r*r);
	atomicAdd(js.g_norm_dist,js.device_X[id]*js.device_X[id]);
}

////////////////////////////////////////////////////////////////////////////////////////////////////////
//--3. Hybrid_3.2()-------
//--@input:device_rowptr,device_col,device_val,device_diag,device_loadVect,device_X,device_tempX,y
//--@output:js.error,js.iteration,js.g_norm_res,js.g_norm_dist
//------------------------------------------------------------------------------------------
//..Hybrid kernels:SPMV & CyclicJacobiWithoutSync:
//---------------------
////////////////////////////////////////////////////////////////////////////////////////////////////////
void Hybrid_3_2(string fp,JacobiStruct js,unsigned int Block_Count,unsigned int totalNodes, std::vector<unsigned int>row_ptr, std::vector<unsigned int>col_ind, std::vector<double>value_vector, std::vector<double>diag_vect,std::vector<double>load_vect,ofstream& myfile)
{
	double total,total_time,start,end_time,init_time,Jacobi_kerneltime=0.0,SpMVtime=0.0,DtoH;
	total=start=omp_get_wtime();
	cudaDeviceReset();
	js.size = totalNodes;
	cudaMalloc((void**)&js.g_norm_res, sizeof(double));
	cudaMalloc((void**)&js.g_norm_dist, sizeof(double));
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
	int  MaxThreadsPerBlock=512;
	unsigned int ThreadsPerBlock,Total_Blocks;
	double blocks_rem=0;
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

			js.chunk=1;
	}
	//------------------------------------------------------------------------------
	//   printf("\n CUDA kernel launch with %d blocks of %d threads ,chunk:%d\n",Total_Blocks, ThreadsPerBlock,js.chunk);
	end_time=omp_get_wtime();
	init_time=end_time-start;
	///////////////////////////////////////////////////////////////////////////////////////////////////
	//----Jacbi Iterative solver code for GPUs-----------------
	/////////////////////////////////////////////////////////////////////////////////////////////////////
	unsigned int k=0;double error,*norm_res,*norm_dist;
	norm_res= (double*)malloc(sizeof(double));
	norm_dist= (double*)malloc(sizeof(double));
	do{
		error=0;
		start=omp_get_wtime();
		SpMV3<<<Total_Blocks,ThreadsPerBlock>>>(js);
		checkCudaErrors(cudaDeviceSynchronize());
		end_time=omp_get_wtime();
		SpMVtime+=end_time-start;

		start=omp_get_wtime();
		CyclicJacobiGlobalAddLocalNorms<<<Total_Blocks,ThreadsPerBlock>>>(js);
		checkCudaErrors(cudaDeviceSynchronize());
		end_time=omp_get_wtime();
		Jacobi_kerneltime+=end_time-start;
		start=omp_get_wtime();
		cudaMemcpy(norm_res,js.g_norm_res, sizeof(double), cudaMemcpyDeviceToHost);
		cudaMemcpy(norm_dist,js.g_norm_dist, sizeof(double), cudaMemcpyDeviceToHost);
		end_time=omp_get_wtime();
		DtoH+=end_time-start;

		error=sqrt(*norm_res)/sqrt(*norm_dist);


		k++;
	}	while (k<TOTAL_ITERATIONS && error>10E-6);
	printf("\nk:%d norm_res:%f norm_dist:%f error:%e :\n",k,*norm_res,*norm_dist,error);
	end_time=omp_get_wtime();
	total_time=end_time-total;
	//printf("Hybrid_3.2 GPU  SpMVtime :%f   Jacbo time, :%f   D TO host:%f ,extra time:%f total_time:%f\n", SpMVtime,Jacobi_kerneltime,DtoH,extratime,total_time);
	hfile.open("results/6.Hybrid_3.2_nochunk.csv", std::ios::app);
	hfile<< fp << "," <<ThreadsPerBlock<<","<<Total_Blocks<<","<<js.chunk<<","<<init_time<<","<<SpMVtime<<","<<Jacobi_kerneltime<<","<<DtoH<<","<<"x"<<","<<total_time;
	hfile<<","<<k<<","<<*norm_res<<","<<*norm_dist<<","<<error<<endl;
	hfile.close();
	myfile<< "," <<ThreadsPerBlock<<","<<Total_Blocks<<","<<js.chunk<<","<<init_time<<","<<SpMVtime<<","<<Jacobi_kerneltime<<","<<DtoH<<","<<"x"<<","<<total_time<<",";
	myfile<<k<<","<<*norm_res<<","<<*norm_dist<<","<<error;

}
