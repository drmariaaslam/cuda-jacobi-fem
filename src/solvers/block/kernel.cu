////////////////////////////////////////////////////////////////////////////////
//                                               //--- Maria Aslam
//---!Host code for Read Nodes , Elements       //--- 24-October,2018
//-- & Populate Stiffness matrix & vector
// --- Apply dirichlet+ CSR and get D-1
//-------------------------------------------------------------------------
// -*---Device code for Jaccobi Solver           //--1-December,2018
//----Allocate chunk of rows per thread .          //@ 19-Jan,2019
//-----CooperativeKernelLaunch to utilize         //-@27-Jan,2019
//    max threads and achieve grid level synchronization
////////////////////////////////////////////////////////////////////////////////
#include "Gmesh.h"
#include "Node.h"
#include "Element.h"
#include "Edge.h"
#include "Triangle.h"
#include"GAdapter.h"
#include "Sparse_Matrix.h"
#include<stdlib.h>
#include<vector>
#include<algorithm>
#include <stdio.h>
#define TOTAL_ITERATIONS 10000000
ofstream hfile, myfile;
///////////////////////////////////////////////////////////////////////////////////////
//-- struct for jacobi kernel-------
///////////////////////////////////////////////////////////////////////////////////////
struct JacobiStruct
{
	unsigned int* device_rowptr, *device_col;
	double *AX,*residual,*device_val, *device_diag,*device_loadVect,* device_X,*device_tempX,*g_norm_res,*g_norm_dist,*g_norm_res_vect,*g_norm_dist_vect,*error;
	unsigned int NNZ,size,*g_mutex,chunk,chunk_nnz,*Iteration;
	bool *sync_flag;
};
#include"BlckHybrid_1.cuh"
#include"BlckHybrid_2.cuh"
#include"BlckHybrid_3.cuh"
#include"BlckFullGpu1.cuh"
//////////////////////////////////////////////////////////////////////////////////////////
//----GPU Jacobi Solvers
//
//////////////////////////////////////////////////////////////////////////////////////////
void GpuJacobiSolvers(unsigned int S,string fp,JacobiStruct js,unsigned int Block_Count,unsigned int totalNodes, std::vector<unsigned int>row_ptr, std::vector<unsigned int>col_ind, std::vector<double>value_vector, std::vector<double>diag_vect,std::vector<double>load_vect,ofstream& myfile)
{
	switch(S)
	{
		case 1:
			Hybrid_1_1(fp,js,Block_Count,totalNodes,row_ptr,col_ind,value_vector,diag_vect,load_vect,myfile);
			break;
		case 2:
			Hybrid_2(fp,js,Block_Count,totalNodes,row_ptr,col_ind,value_vector,diag_vect,load_vect,myfile);
			break;
		case 3:
			Hybrid_2_1(fp,js,Block_Count,totalNodes,row_ptr,col_ind,value_vector,diag_vect,load_vect,myfile);
			break;
		case 4:
			Hybrid_3(fp,js,Block_Count,totalNodes,row_ptr,col_ind,value_vector,diag_vect,load_vect,myfile);
			break;
		case 5:
			Hybrid_3_1(fp,js,Block_Count,totalNodes,row_ptr,col_ind,value_vector,diag_vect,load_vect,myfile);
			break;
		case 6:
			Hybrid_3_2(fp,js,Block_Count,totalNodes,row_ptr,col_ind,value_vector,diag_vect,load_vect,myfile);
			break;
		case 7:
			FullGpuButterfly(fp,js,Block_Count,totalNodes,row_ptr,col_ind,value_vector,diag_vect,load_vect,myfile);
			break;
		case 8:
			FullGpuAddBlock(fp,js,Block_Count,totalNodes,row_ptr,col_ind,value_vector,diag_vect,load_vect,myfile);
			break;
		case 9:
			FullGpuGAddlocl(fp,js,Block_Count,totalNodes,row_ptr,col_ind,value_vector,diag_vect,load_vect,myfile);
			break;

		default:
			printf("\n Failed to launch any Solver");
	}

}
///////////////////////////////////////////////////////////////////////////////////////
//-- Element factory parallel version-------
///////////////////////////////////////////////////////////////////////////////////////
void elementFactory(string fp,unsigned int &totalNodes,unsigned int &totalelements,std::vector<Node*>&node_list,std::vector<Element*> &ele_list,std::list<unsigned int> &direc_dofs_list)
{
	unsigned int dirc_bnd_list[] = { 1, 2 };
	std::vector<double>vecPt;
	vector<unsigned long>ele_data;
	unsigned int  nid = 0, ele_id = 0;

#pragma omp parallel default(none) private(vecPt,nid) shared(std::cout,totalNodes,node_list, fp)
	{
		Gmesh gm(fp);
		unsigned int tid = omp_get_thread_num();
		unsigned int totalThreads = omp_get_num_threads();
		totalNodes = gm.getNodesCount();
		unsigned int chk = totalNodes / totalThreads;
		unsigned int rem = totalNodes % totalThreads;
		unsigned int startNodeId = 0;
		unsigned int endNodeId = 0;
#pragma omp single
		node_list.resize(totalNodes + 1);
		if (tid < rem)
		{
			startNodeId = chk * tid + tid;
			endNodeId = chk * (tid + 1) + tid;
		}
		else
		{
			startNodeId = chk * tid + rem;
			endNodeId = chk * (tid + 1) + (rem - 1);
		}

		gm.setNodePointertoNodeID(startNodeId + 1, tid, totalThreads);
		while (startNodeId <= endNodeId)
		{
			//read nodes from file
			gm.getNode(vecPt, nid);
			Node* point = new Node();
			point->set_x(vecPt[0]);
			point->set_y(vecPt[1]);
			point->set_z(vecPt[2]);
			node_list[startNodeId] = point;
			startNodeId++;
		}
	}
#pragma omp parallel default(none) private(ele_data,ele_id) shared(std::cout,ele_list,fp,totalelements,direc_dofs_list,dirc_bnd_list)
	{
		unsigned int tid = omp_get_thread_num();
		Gmesh gme(fp, tid);
		unsigned int totalThreads = omp_get_num_threads();
		totalelements = gme.getElementsCount();
		unsigned int chk = totalelements / totalThreads;
		unsigned int rem = totalelements % totalThreads;
		unsigned int startId = 0;
		unsigned int endId = 0;
#pragma omp single
		ele_list.resize(totalelements);
		if (tid < rem)
		{
			startId = chk * tid + tid;
			endId = chk * (tid + 1) + tid;
		}
		else
		{
			startId = chk * tid + rem;
			endId = chk * (tid + 1) + (rem - 1);
		}
		gme.setElementPointertoElementID(startId + 1, tid, totalThreads);
		while (startId <= endId)
		{
			//----read data from file-----
			if (gme.getElement(ele_data, ele_id, tid))
			{

				Element *ele = NULL;
				if (ele_data[0] == 1)
				{
					Edge* edge = new Edge();
					edge->setBoundaryId((int)ele_data[3]);
					edge->setElementType(ele_data[0]);
					edge->setNodeIds(ele_data[1], ele_data[2]);
					ele = edge;
					if (ele_data[3] == dirc_bnd_list[0] ||
							ele_data[3] == dirc_bnd_list[1])
					{

						direc_dofs_list.push_back((unsigned int)ele_data[1]);
						direc_dofs_list.push_back((unsigned int)ele_data[2]);
					}
					ele_list[startId - 4] = ele;
				}
				else if (ele_data[0] == 2)
				{
					Triangle* triangle = new Triangle();
					triangle->setBoundaryId(ele_data[4]);
					triangle->setElementType(ele_data[0]);
					triangle->setNodeIds(ele_data[1], ele_data[2], ele_data[3]);
					ele = triangle;
					ele_list[startId - 4] = ele;
				}
			}
			startId++;
		}

	}
}

//-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-
//---------------Construct Equation()---------------------
//--@input parametrs:totalnode,total ele,node_list & element list
//--@ output: Stiffness matrix and load vector
//-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
bool constructeEquationData( unsigned int total_node, unsigned int total_element, std::vector<Node*> *node_list, std::vector<Element*>* element_list, Sparse_Matrix* sparse_matrix, std::vector<double>* load_vector)
{

	std::vector<Sparse_Matrix*> l_sparse_matrix;
	std::vector< std::vector<double>* > l_load_vector;
#pragma omp parallel default(none) shared(std::cout, total_node, total_element, element_list, node_list, load_vector, sparse_matrix, l_load_vector, l_sparse_matrix)
	{
		//double s = omp_get_wtime();
		int total_threads = omp_get_num_threads();
		int thread_id = omp_get_thread_num();
		int chunk_size = total_element / total_threads;
		int extra_chunks = total_element - (chunk_size * total_threads);
		int s_id = 0, e_id = 0;
		if (thread_id < extra_chunks)
		{
			s_id = chunk_size * thread_id + thread_id;
			e_id = s_id + chunk_size;
		}
		else
		{
			s_id = chunk_size * thread_id + extra_chunks;
			e_id = s_id + chunk_size - 1;
		}
#pragma omp single
		{
			l_sparse_matrix.resize(total_threads);
			l_load_vector.resize(total_threads);
		}

		if (thread_id == 0)
		{
			l_sparse_matrix[thread_id] = sparse_matrix;
			l_load_vector[thread_id] = load_vector;
		}
		else
		{
			l_sparse_matrix[thread_id] = new Sparse_Matrix(total_node, total_node);
			l_load_vector[thread_id] = new std::vector<double>(total_node, 0);

		}

		for (int id = s_id; id <= e_id; id++)
		{
			(*element_list)[id]->allocateNodes(node_list);

			(*element_list)[id]->Assemble();
			//(*element_list)[id]->print();
			(*element_list)[id]->getLoadVector(l_load_vector[thread_id]);
			(*element_list)[id]->getStiffnesMatrix(l_sparse_matrix[thread_id]);
		}
		//total iterations to gather data.
		double total_iterations = log2(total_threads);
#pragma omp barrier

		for (unsigned i = 1; i <= ceil(total_iterations); i++)
		{
			int tmp1 = (int)pow(2.0, i);
			int tmp2 = (int)pow(2.0, i - 1);
			if (((thread_id % (int)tmp1) == 0) && (thread_id + tmp2 < total_threads))
			{
				for (unsigned int j = 0; j<total_node; j++)
					(*l_load_vector[thread_id])[j] += (*l_load_vector[thread_id + tmp2])[j];
				delete (l_load_vector[thread_id + tmp2]);
				l_sparse_matrix[thread_id + tmp2]->addTo(*l_sparse_matrix[thread_id]);
				delete (l_sparse_matrix[thread_id + tmp2]);
			}
#pragma omp barrier
		}
	}
	return true;
}


//-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
//
//-------Parallel dirichlete Condition------------------------------
//
//-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+

void applyDirichletConstratintsParallel(Sparse_Matrix* sparse_matrix, std::vector<double>* load_vector, std::list<unsigned int>* dList)
{
	dList->sort();
	sparse_matrix->removeRows(*dList);

#pragma omp parallel default(none) shared(sparse_matrix, load_vector, dList)
	{
		unsigned int totalRows = sparse_matrix->nrows();
		unsigned int totalThreads = omp_get_num_threads();
		unsigned int threadId = omp_get_thread_num();
		unsigned int chunksize = totalRows / totalThreads;
		unsigned int remainder = totalRows % totalThreads;
		unsigned int startRID = 0,endRID = 0;
		if (threadId < remainder)
		{
			startRID = (chunksize * threadId) + threadId;
			endRID = startRID + chunksize;
		}
		else
		{
			startRID = (chunksize * threadId) + remainder;
			endRID = startRID + (chunksize - 1);
		}
		// clearing Dirichlet columns from all the rows.
		for (unsigned int i = startRID; i <= endRID; i++)
			sparse_matrix->removeColsFromRow(i, *dList);
	}// pragma omp parallel
	std::list<unsigned int>::iterator dStr = dList->begin();
	std::list<unsigned int>::iterator dEnd = dList->end();
	for (; dStr != dEnd; dStr++)
	{
		sparse_matrix->setValue(*dStr, *dStr, 1);
		(*load_vector)[*dStr] = 0;
	}
}


//////////////////////////////////////////////////////////////////////////////
//---------------Sparse Matrix Compresssed Sparse Row()---------------------
//--@input parametrs:Stiffness matrix
//
/////////////////////////////////////////////////////////////////////////////
void Sparse_MatrixCSR( Sparse_Matrix* sparse_matrix, std::vector<unsigned int>& row_vector, std::vector<unsigned int>& col_indices, std::vector<double>&values,std::vector<double>&diag_vect)
{

	unsigned int total_rows = sparse_matrix->nrows();
	row_vector.resize(total_rows + 1);
	diag_vect.resize(total_rows);
	row_vector[0] = 0;
#pragma omp parallel default(none) shared(std::cout,total_rows, sparse_matrix,row_vector,col_indices,values,diag_vect)
	{
		int total_threads = omp_get_num_threads();
		int thread_id = omp_get_thread_num();
		unsigned int chk = total_rows / total_threads;
		unsigned int rem = total_rows % total_threads;
		unsigned int startRowId = 0;
		unsigned int endRowId = 0,local_count=0;
		if (thread_id < rem)
		{
			startRowId = chk * thread_id + thread_id;
			endRowId = chk * (thread_id + 1) + thread_id;
		}
		else
		{
			startRowId = chk * thread_id + rem;
			endRowId = chk * (thread_id + 1) + (rem - 1);
		}
		sparse_matrix->CompressSparseRows(total_threads,thread_id,startRowId,endRowId+1,local_count, row_vector, col_indices, values);
		sparse_matrix->getDiagonal_vector(total_threads, thread_id, startRowId, endRowId+1,diag_vect);
	}

}

////////////////////////////////////////////////////////////////////////////
//---- Parallel jacobi Solver on Shared Memory
//
///////////////////////////////////////////////////////////////////////////


void JacobiSolverParallel(std::vector<double>load_vect, Sparse_Matrix* sparse_matrix, std::vector<unsigned int>row_ptr, std::vector<unsigned int>col_ind, std::vector<double>values, std::vector<double>Diag_vect, std::vector<double>&host_X,ofstream& myfile)
{
	//std::cout << "Jacobi Solver is activated .... " << std::endl;
	unsigned  int total_rows = sparse_matrix->nrows();
	double norm_distance = 0;
	double norm_residual = 0;
	std::vector<double>r(total_rows, 0);
#pragma omp parallel default(none) shared(std::cout,myfile,total_rows,row_ptr,col_ind,values,Diag_vect,load_vect,host_X,r,norm_distance,norm_residual)
	{
		int total_threads = omp_get_num_threads();
		int tid = omp_get_thread_num();
#pragma omp single
		cout<<"tid:"<<tid<<endl;
		unsigned int k = 0;
		register double tmp = 0;
		double error_diff=0.0;
		do
		{

#pragma omp for
			for (int i = 0; i < total_rows; i++)
			{
				tmp = 0;
				for (unsigned int j = row_ptr[i]; j < row_ptr[i + 1]; j++)
					tmp += values[j] * host_X[col_ind[j]];
				r[i] = load_vect[i] - tmp;
			}
			norm_distance = 0, norm_residual = 0;
#pragma omp barrier
#pragma omp for reduction(+:norm_residual,norm_distance)
			for (int i = 0; i < total_rows; i++)
			{
				host_X[i] += Diag_vect[i] * r[i];
				norm_residual += r[i] * r[i];
				norm_distance += host_X[i] * host_X[i];
			}
			error_diff = sqrt(norm_residual) / sqrt(norm_distance);
			k++;
		}while (k < TOTAL_ITERATIONS && error_diff>10E-6);
		if (tid == 0)
			printf("\n Iteration:%d, g_norm_res :%e, g_norm_dist:%e,--->error:%e \n",k, norm_residual,norm_distance , error_diff);
#pragma omp single
		myfile<< "," << k << "," << norm_distance << "," << norm_residual << "," << error_diff;
	}
}
//-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
//---------------main function()---------------------
//-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+

int main(int argc, char *argv[]) {
	string fp;
	string out_file = "results.csv";
	int threads = 1;
	int S = -1;
	for (int i = 1; i < argc; i++)
	{
		if (strcmp(argv[i], "-f") == 0 && i + 1 < argc)      fp = argv[++i];
		else if (strcmp(argv[i], "-t") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
		else if (strcmp(argv[i], "-s") == 0 && i + 1 < argc) S = atoi(argv[++i]);
		else if (strcmp(argv[i], "-o") == 0 && i + 1 < argc) out_file = argv[++i];
	}
	if (fp.empty() || S < 0 || threads < 1)
	{
		std::cout << "Usage: " << argv[0] << " -f mesh.msh -t omp_threads -s solver [-o results.csv]\n"
		          << "  solver 0   : CPU OpenMP Jacobi (shared memory)\n"
		          << "  solver 1-6 : hybrid CPU-GPU Jacobi (Hybrid 1.1, 2, 2.1, 3, 3.1, 3.2)\n"
		          << "  solver 7-9 : full-GPU cooperative-groups Jacobi (where available)" << std::endl;
		return 1;
	}

	omp_set_num_threads(threads);
	cout<<"\n Solver no :"<<S<<endl;

	std::vector<Node*>node_list;
	std::vector<Element*> ele_list;
	unsigned int totalNodes,totalelements ;
	std::list<unsigned int> direc_dofs_list;
	double end_time=0,total_time=0,start=0, elementFactory_time = 0, Population_time = 0, Dirchlt_time = 0, CSR_time = 0,jstime=0;
	//-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
	//------------ Parallel Region for nodes---- Start!! ------------------------
	//-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
	total_time=start = omp_get_wtime();
	elementFactory(fp,totalNodes,totalelements,node_list,ele_list,direc_dofs_list);
	end_time = omp_get_wtime();
	elementFactory_time = end_time - start;
	// cout<<"Element factory time:"<<elementFactory_time<<endl;
	///////////////////////////////////////////////////////////////
	//-------Construct equation---------------------
	///////////////////////////////////////////////////////////////
	Sparse_Matrix* sparse_matrix = new Sparse_Matrix(totalNodes, totalNodes);
	std::vector<double> load_vector(totalNodes, 0);
	start = omp_get_wtime();
	constructeEquationData(totalNodes, (totalelements - 4), &node_list, &ele_list, sparse_matrix, &load_vector);
	end_time = omp_get_wtime();
	Population_time = end_time - start;
	//cout<<"population time:"<<Population_time<<endl;
	//-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
	//-------Apply dirichlete Condition-------------------------------------
	//-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
	start = omp_get_wtime();
	applyDirichletConstratintsParallel(sparse_matrix, &load_vector,&direc_dofs_list);
	end_time = omp_get_wtime();
	Dirchlt_time = end_time - start;
	//-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
	//-------Compress Sparse Row------------------------------
	//-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+
	std::vector<unsigned int>row_ptr;
	std::vector<unsigned int>col_ptr;
	std::vector<double>value_vector;
	std::vector<double>diag_vector;
	std::vector<double>host_X(totalNodes);
	start = omp_get_wtime();
	Sparse_MatrixCSR(sparse_matrix, row_ptr, col_ptr, value_vector,diag_vector);
	end_time = omp_get_wtime();
	CSR_time = end_time - start;
	cout<<"CSR time:"<<CSR_time<<endl;
	/***********************************************************
	 **********************************************************/
	myfile.open(out_file.c_str(), std::ios::app);
	myfile << fp << "," << totalNodes << "," << totalelements<<","<<sparse_matrix->getNNZCount()<<","<<sparse_matrix->maxRowSize()<< "," << threads  << ","<<elementFactory_time;
	////////////////////////////////////////////////////////////////////////////
	//*------ Jacobi Solver------------------------------
	///////////////////////////////////////////////////////////////////////////

	start = omp_get_wtime();
	if (S == 0)
		JacobiSolverParallel(load_vector, sparse_matrix, row_ptr, col_ptr, value_vector, diag_vector, host_X,myfile);
	end_time = omp_get_wtime();
	jstime = end_time - start;
	double sMemtime=end_time-total_time;

	///////////////////////////////////////////////////////
	//----------write results to csv file
	/////////////////////////////////////////////////////

	myfile << "," << Population_time<< "," << Dirchlt_time<< "," << CSR_time <<","<<jstime<<","<< sMemtime;
	if (S == 0)
	{
		myfile << endl;
		myfile.close();
		printf("\n CPU OpenMP Jacobi time:%e, total time:%e\n", jstime, sMemtime);
		return 0;
	}

	//	std::cout << "\n Kernel launch Activated:" <<std::endl;
	JacobiStruct js;
	//-------------------------------------------------------------------------------------
	/*---get device properties--------------------------------------------------*/
	cudaDeviceProp deviceProp = { 0 };
	int ThreadsPerBlock ,Total_Blocks,MaxThreadsPerBlock=1024,numBlocksPerSm = 0;
	int numSMs,sMemSize = 3*sizeof(float)*ThreadsPerBlock;
	int dev = findCudaDevice(argc, (const char **)argv);
	checkCudaErrors(cudaGetDeviceProperties(&deviceProp, dev));
	if (!deviceProp.cooperativeLaunch)
	{
		printf("\nSelected GPU (%d) does not support Cooperative Kernel Launch, Waiving the run\n", dev);
		exit(EXIT_WAIVED);
	}
	checkCudaErrors(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocksPerSm, JacobiCooprativBSolver,MaxThreadsPerBlock, sMemSize));
	numSMs =deviceProp.multiProcessorCount;
	unsigned int Block_Count=numSMs*numBlocksPerSm;
	int MAXTHREADS=numSMs*numBlocksPerSm*1024;
	 printf("\nActive blocksPerSM:%d -->SMs:%d,-->threadsPer Block: %d ,total threads:%d\n",numBlocksPerSm,numSMs,MaxThreadsPerBlock,(numSMs*numBlocksPerSm*MaxThreadsPerBlock));

	//----------------------------------------------------------------------------------------

	start=omp_get_wtime();
	GpuJacobiSolvers(S,fp,js,Block_Count,totalNodes,row_ptr,col_ptr,value_vector,diag_vector,load_vector,myfile);
	end_time=omp_get_wtime();
	double Solvertime=end_time-start;
	double totalApptime=end_time-total_time;
	myfile<<","<<totalApptime<<","<<S<<endl;
	myfile.close();
	printf("\n Gpu Solver Time:%e ,Shared Memory time:%e,\t  Total App time:%e\n",Solvertime,sMemtime,totalApptime);

	return 0;
}
