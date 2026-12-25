#pragma once
#include"GAdapter.h"
#include<string>
#include<vector>
#include<stdlib.h>
class Gmesh :public GAdapter
{
private:
	string file_name;
	unsigned int StartID;
	unsigned int tot_nodes;
	unsigned int tot_elements;
	unsigned int tID,threadCount;
	void initializeNodePtr();
	void initializeElementPtr();
public:
	Gmesh();
	~Gmesh();
	Gmesh(string &filePath);
	Gmesh(string &filePath,int tid);
	unsigned int getNodesCount() { return tot_nodes; };
	unsigned int getElementsCount() { return tot_elements; };
	bool setNodePointertoNodeID(unsigned int nodeId,unsigned int  tid,unsigned int threads);
	bool setElementPointertoElementID(unsigned int elementId, unsigned int  tid, unsigned int threads);
	bool getNode(vector<double>&points,unsigned int &index);
	bool getElement(vector<unsigned long int>&element, unsigned int &index,unsigned int tid);
};
