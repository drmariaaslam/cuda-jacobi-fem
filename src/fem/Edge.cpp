#include "Edge.h"


Edge::Edge(void)
{
	force = 0.0;
}

Edge::Edge(std::vector<Node*>* node_ptr, int N1, int N2, int Boundary_id, double pressure)
{
	this->force = pressure;
	allocateNodes(node_ptr);
	setNodeIds(N1, N2);
	setBoundaryId(Boundary_id);
}

void Edge::setNodeIds(int node1_id, int node2_id)
{
	this->eNodeIDs[0] = node1_id;
	this->eNodeIDs[1] = node2_id;
}

int Edge::getNoOfNodeIDs()
{
	return No_Edge_Nodes;
}

void Edge::print()
{
	std::cout << "This is edge elemene composed of node ids " << eNodeIDs[0] << ", " << eNodeIDs[1] << std::endl;
	std::cout << "Boundary Id = " << this->Boundary_id << std::endl;
	std::cout << "Length  = " << this->getLength() << std::endl;

	double x0 = (*pNode)[eNodeIDs[0]]->get_x();
	double y0 = (*pNode)[eNodeIDs[0]]->get_y();
	double x1 = (*pNode)[eNodeIDs[1]]->get_x();
	double y1 = (*pNode)[eNodeIDs[1]]->get_y();
	std::cout << "Node[" << eNodeIDs[0] << "] cordinates are <" << x0 << ", " << y0 << ">." << std::endl;
	std::cout << "Node[" << eNodeIDs[1] << "] cordinates are <" << x1 << ", " << y1 << ">." << std::endl;
}

double Edge::getLength()
{
	double length = sqrt(pow((double)(*pNode)[eNodeIDs[0]]->get_x() - (double)(*pNode)[eNodeIDs[1]]->get_y(), 2) + pow((double)(*pNode)[eNodeIDs[0]]->get_y() - (double)(*pNode)[eNodeIDs[1]]->get_y(), 2));
	return length;
}

void Edge::Assemble()
{
	//std::cout<<"EdageElement::Assemble still to be implemented ..... \n";
}

void  Edge::getStiffnesMatrix(Sparse_Matrix* pSM)
{
	//std::cout<<"EdageElement::Stiffness_Matrix still to be implemented ..... \n";
}

//void Edge::getStiffnesMatrix(Stiffness_Matrix_OMP* pSM)
//{
//	// No need to implement as edge elements do not contribute in solution stiffness matrix.
//}

void Edge::getLoadVector(std::vector<double>* pLV)
{
	double length = getLength();
	for (unsigned int i = 0; i<No_Edge_Nodes; i++)
		(*pLV)[eNodeIDs[i]] += length * 3.0 * force / 6.0;
}

//void Edge::getLoadVector(Vector_OMP* pLV)
//{
//	double length = getLength();
//	for (unsigned int i = 0; i<NO_EDGE_NODES; i++)
//		(*pLV)[eNodeIDs[i]] += length * 3.0 * force / 6.0;
//}
