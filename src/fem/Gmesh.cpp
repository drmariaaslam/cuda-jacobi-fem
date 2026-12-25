#include"Gmesh.h"
Gmesh::Gmesh()
{};
Gmesh::~Gmesh()
{};
Gmesh::Gmesh(string &filename):file_name(filename)
{
	initializeNodePtr();

}
Gmesh::Gmesh(string &filename,int tid) : file_name(filename)
{
	initializeNodePtr();
	initializeElementPtr();
}
///////////////////////////////////////////////////////////
//---- initializeNodePtr
//---@ initializeNodePtr is used to open a gmsh file
//---@ and set the f_node pointer to first node in file.
//////////////////////////////////////////////////////////
void Gmesh::initializeNodePtr()
{
	string line;
	f_node.open(file_name.c_str(), ifstream::in);
	if (f_node.is_open())
	{
		//cout << "file is opened successfullly" << endl;
	}
	else
	{
		cout << "file not open " << endl;
		exit(0);
	}
	do {
		getline(f_node, line);
	} while ((line.find("$Nodes")) == string::npos);
	getline(f_node, line);
	tot_nodes = strtoul(line.c_str(), NULL, 0);
}

//////////////////////////////////////////////////////////////////
//-- initializeElementPtr
//--@ initializeElementPtr is used to open a gmsh file
//--@ and set the f_elem pointer to first element in file.
/////////////////////////////////////////////////////////////////
void Gmesh::initializeElementPtr()
{
	string line;
	f_elem.open(file_name.c_str(), ifstream::in);
	if (f_elem.is_open())
	{//cout << "file is opened successfullly" << endl;
	}
	else
	{
		cout << "file not open " << endl;
		exit(0);
	}
	/*do {
	  getline(f_elem, line);
	  } while ((line.find("$Elements")) == string::npos);*/
	for (int count = 0; count < tot_nodes+7; count++)
		f_elem.ignore(255, '\n');
	getline(f_elem, line);
	tot_elements = strtoul(line.c_str(), NULL, 0);

}
//////////////////////////////////////////////////////////////////////////////////////////
//--This function will initialize the node file pointer to the provided node Id
//--@ It will return false if the nodeId is 0 or greater then total nodes.
//--@ It will return true only if it has found the node id.
//--@ It will return false if it is not able to find the nodeID.
////////////////////////////////////////////////////////////////////////////////////////

bool Gmesh::setNodePointertoNodeID(unsigned int nodeID,unsigned int tid,unsigned int threads)
{
	string line;
	unsigned int index,count;
	size_t i = 0,j=0;
	if (nodeID == 0 || nodeID >tot_nodes) return false;
	if (f_node.is_open()&& threads>0)
	{ // skip lines for slave threads until index not equal to startNodeID
		for (count = 0; count<nodeID-1; count++)
		{
			f_node.ignore(255, '\n');
		}
	}
	/*getline(f_node, line);
	  j = line.find(" ", i);
	  index = strtoul((line.substr(i, j)).c_str(), NULL, 0);
	  std::cout <<endl<< " thread[" << tid << "] index" << index << endl;*/
	return true;
}
////////////////////////////////////////////////////////////
//------getNode
//----@ getNodes is used to get nodes from file
//----@output parameters: node vetor,node id
///////////////////////////////////////////////////////////

bool Gmesh::getNode(vector<double>&points, unsigned int &index)
{
	string line;
	if (f_node.is_open())
	{
		getline(f_node, line);
		points.erase(points.begin(), points.end());
		points.clear();
		points.resize(3);
		//vector index
		size_t i = 0;
		size_t j = line.find(" ", i);
		index = strtoul((line.substr(i, j)).c_str(),NULL, 0);
		//point coordinates
		for (unsigned int c = 0; c < 3; c++)
		{
			i = j + 1;
			j = line.find(" ", i);
			points[c]=strtod((line.substr(i, j)).c_str(),0);
		}
		return true;
	}
	return false;
}
////////////////////////////////////////////////////////////////////////////////////////////
//--This function will initialize the element file pointer to the provided element Id     /
//--@ It will return false if the elementId is 0 or greater then total elements.         /
//--@ It will return true only if it has found the element id.                          /
//--@ It will return false if it is not able to find the elementID.                    /
///////////////////////////////////////////////////////////////////////////////////////
bool Gmesh::setElementPointertoElementID(unsigned int elementId, unsigned int  tid,unsigned int threads)
{
	string line;
	unsigned int i=0,j=0,count,elementIndex=0;
	if (elementId == 0 || elementId > tot_elements) return false;
	if (f_elem.is_open())
	{
		for (count = 0; count<elementId-1; count++)
			f_elem.ignore(255,'\n');
	}
	/*getline(f_elem, line);
	  j = line.find(" ", i);
	  elementIndex = strtoul((line.substr(i, j)).c_str(), NULL, 0);
	  std::cout <<endl<< " thread[" << tid << "] elemnt index" << elementIndex << endl;*/
	return true;
}
/////////////////////////////////////////////////////////////
//------getElement
//----@ getElement is used to get elements from file
//----@output parameters: elment vetor,elemnt id
////////////////////////////////////////////////////////////
bool Gmesh::getElement(std::vector<unsigned long int>&element, unsigned int &index,unsigned int tid)
{
	string line;
	if (f_elem.is_open())
	{
		getline(f_elem, line);
		if ((line.find("$endelements")) != string::npos)
		{
			cout << "end element found.";
			f_elem.close();
			return false;
		}
		element.erase(element.begin(), element.end());
		element.clear();
		element.resize(9);
		vector <unsigned int> parameters;
		size_t i, j;
		i = j = 0;
		i = line.find(" ", j);
		unsigned int ind = strtoul((line.substr(j, i)).c_str(), NULL, 0);
		j = line.find(" ", i + 1);
		while (i != string::npos)
		{
			parameters.push_back(strtoul((line.substr(i, j)).c_str(), NULL, 0));
			i = line.find(" ", j);
			j = line.find(" ", i + 1);
		}
		if (parameters[0] == EDGE)
		{
			element[0]=parameters[0];
			for (unsigned int i = 1; i < 3; i++)
				element[i]=(parameters[parameters[1] + i + 1] - 1);
			element[3]=(parameters[3] - 1);    // boundary id.
			index = ind;
		}
		else if (parameters[0] == TRIANGLE)
		{
			element[0]=(parameters[0]);
			for (unsigned int i = 1; i < 4; i++)
				element[i]=(parameters[parameters[1] + i + 1] - 1);
			element[4]=(parameters[3] - 1);    //  boundary id.
			index = ind;
		}
		else
		{
			index=ind;
			element[0]=0; // Default element id
		}
		return true;
	}
	return false;
}
