#pragma once
#include <map>
#include"Node.h"
#include "Sparse_Matrix.h"
class Element
{
protected:
	std::vector<Node*>*pNode;
	int Boundary_id;
	int  element_type;
public:
	Element(void);
	~Element(void);
	virtual void setBoundaryId(int);
	virtual int  getBoundaryId();
	virtual int  getNoOfNodeIDs() = 0;
	virtual int  getElementType();
	virtual void setElementType(int);
	void allocateNodes(std::vector<Node*>* list_of_nodes);
	virtual void print() = 0;
	virtual void Assemble() = 0;
	virtual void getStiffnesMatrix(Sparse_Matrix* pSM) = 0;
	virtual void getLoadVector(std::vector<double>* pLV) = 0;
	};
