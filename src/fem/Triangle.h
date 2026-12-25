#pragma once
#include <math.h>
#include"Element.h"
#include "Node.h"
#include "Sparse_Matrix.h"

#define Triangle_Nodes 3
class Triangle :public Element
{
public:
	// Constructors and Destructor......
	Triangle(void);
	~Triangle(void);
	void setNodeIds(int node1_id, int node2_id, int node3_id);
	virtual void print();
	virtual void Assemble();
	virtual int getNoOfNodeIDs();
	virtual void getStiffnesMatrix(Sparse_Matrix* pSM);
	//virtual void getStiffnesMatrix(Stiffness_Matrix_OMP* pSM);
	virtual void setGlobalNodeIDs(vector<unsigned long>*);
	virtual void getLoadVector(std::vector<double>* pLV);
	//virtual void getLoadVector(Vector_OMP* pLV);
private:
	//private Data
	Node eTangents[Triangle_Nodes];
	int eNodeIDs[Triangle_Nodes];
	double _Poisson;
	double force;
	// Private Function......
	double getArea();
	void setTangents();
};// end of class paranthesis
