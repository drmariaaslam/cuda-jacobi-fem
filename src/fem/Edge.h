#pragma once
#include <math.h>
#include "Node.h"
#include "Element.h"

//#define NO_EDGE_NODES 2
#define No_Edge_Nodes 2
class Edge :public Element
{
public:
	Edge();
	Edge(std::vector<Node*>* node_ptr, int N1, int N2, int Boundary_id, double pressure);
	virtual int getNoOfNodeIDs();
	void setNodeIds(int node1_id, int node2_id);
	void print();
	virtual void Assemble();
	virtual void getStiffnesMatrix(Sparse_Matrix* pSM);
	//virtual void getStiffnesMatrix(Stiffness_Matrix_OMP* pSM);
	virtual void getLoadVector(std::vector<double>* pLV);
	//virtual void getLoadVector(Vector_OMP* pLV);
private:
	int  eNodeIDs[No_Edge_Nodes];
	double getLength();
	double force;
	/*int edge_x,edge_y;*/

};
