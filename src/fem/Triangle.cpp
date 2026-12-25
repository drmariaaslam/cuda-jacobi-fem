#include "Triangle.h"

Triangle::Triangle(void)
{
	setElementType(2);
	// Initializing Node IDs.
	eNodeIDs[0] = 0;
	eNodeIDs[1] = 0;
	eNodeIDs[2] = 0;
	// Initializing Coeffecients.
	_Poisson = 1.0;
	this->force = 1.0;
}

Triangle::~Triangle(void)
{
	//cout<<"-- TriangleElement distructor -- "<<endl;
}

int Triangle::getNoOfNodeIDs()
{
	return Triangle_Nodes;
}

void Triangle::setNodeIds(int node1_id, int node2_id, int node3_id)
{
	this->eNodeIDs[0] = node1_id;
	this->eNodeIDs[1] = node2_id;
	this->eNodeIDs[2] = node3_id;
}

void Triangle::print()
{
	std::cout << "This is triangle element composed of node ids " << eNodeIDs[0] << ", " << eNodeIDs[1] << ", " << eNodeIDs[2] << std::endl;
	std::cout << "Boundary Id = " << this->Boundary_id << std::endl;
	double x0 = (*pNode)[eNodeIDs[0]]->get_x();
	double y0 = (*pNode)[eNodeIDs[0]]->get_y();
	double x1 = (*pNode)[eNodeIDs[1]]->get_x();
	double y1 = (*pNode)[eNodeIDs[1]]->get_y();
	double x2 = (*pNode)[eNodeIDs[2]]->get_x();
	double y2 = (*pNode)[eNodeIDs[2]]->get_y();
	std::cout << "Node[" << eNodeIDs[0] << "] cordinates are <" << x0 << ", " << y0 << ">." << std::endl;
	std::cout << "Node[" << eNodeIDs[1] << "] cordinates are <" << x1 << ", " << y1 << ">." << std::endl;
	std::cout << "Node[" << eNodeIDs[2] << "] cordinates are <" << x2 << ", " << y2 << ">." << std::endl;
}

double Triangle::getArea()
{
	double x = (*pNode)[eNodeIDs[1]]->get_x() - (*pNode)[eNodeIDs[0]]->get_x();
	double y = (*pNode)[eNodeIDs[1]]->get_y() - (*pNode)[eNodeIDs[0]]->get_y();
	double a = sqrt(x*x + y*y);

	x = (*pNode)[eNodeIDs[2]]->get_x() - (*pNode)[eNodeIDs[1]]->get_x();
	y = (*pNode)[eNodeIDs[2]]->get_y() - (*pNode)[eNodeIDs[1]]->get_y();
	double b = sqrt(x*x + y*y);

	x = (*pNode)[eNodeIDs[0]]->get_x() - (*pNode)[eNodeIDs[2]]->get_x();
	y = (*pNode)[eNodeIDs[0]]->get_y() - (*pNode)[eNodeIDs[2]]->get_y();
	double c = sqrt(x*x + y*y);

	double s = (a + b + c) / 2;
	double area = sqrt(s*(s - a)*(s - b)*(s - c));
	return area;
}


void Triangle::setTangents()
{
	eTangents[0].set_x((*pNode)[eNodeIDs[2]]->get_y() - (*pNode)[eNodeIDs[1]]->get_y());
	eTangents[0].set_y((*pNode)[eNodeIDs[2]]->get_x() - (*pNode)[eNodeIDs[1]]->get_x());

	eTangents[1].set_x((*pNode)[eNodeIDs[0]]->get_y() - (*pNode)[eNodeIDs[2]]->get_y());
	eTangents[1].set_y((*pNode)[eNodeIDs[0]]->get_x() - (*pNode)[eNodeIDs[2]]->get_x());

	eTangents[2].set_x((*pNode)[eNodeIDs[1]]->get_y() - (*pNode)[eNodeIDs[0]]->get_y());
	eTangents[2].set_y((*pNode)[eNodeIDs[1]]->get_x() - (*pNode)[eNodeIDs[0]]->get_x());
}

void Triangle::Assemble()
{
	//std::cout<<"TriangleElement::Assemble still to be implemented ..... \n";

	setTangents();

}

void Triangle::getStiffnesMatrix(Sparse_Matrix* pSM)
{
	double stiffness = 0.0;
	double Area = getArea();
	double Poisson = _Poisson / (4 * Area);

	for (int idx_i = 0; idx_i<Triangle_Nodes; idx_i++)
	{
		//cout << "[ " ;
		for (int idx_j = 0; idx_j<Triangle_Nodes; idx_j++)
		{
			stiffness = Poisson * (eTangents[idx_j].get_y() * eTangents[idx_i].get_y() + eTangents[idx_j].get_x() * eTangents[idx_i].get_x());
			pSM->addValue(eNodeIDs[idx_i], eNodeIDs[idx_j], stiffness);
		}
	}
}

void Triangle::setGlobalNodeIDs(vector<unsigned long> *ids)
{
	eNodeIDs[0] = ids->at(0);
	eNodeIDs[1] = ids->at(1);
	eNodeIDs[2] = ids->at(2);
}

void Triangle::getLoadVector(std::vector<double>* pLV)
{
	double area = getArea();
	for (int idx_j = 0; idx_j<Triangle_Nodes; idx_j++)
		(*pLV)[eNodeIDs[idx_j]] += force * area / 6.0;

}
