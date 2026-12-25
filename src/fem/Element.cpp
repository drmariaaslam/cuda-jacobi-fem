#include "Element.h"

Element::Element(void) {}

Element::~Element(void) {}

void  Element::setBoundaryId(int b_id)
{
	Boundary_id = b_id;
	//	std::cout<<"the boundary id "<<Boundary_id<<std::endl;
}

int Element::getBoundaryId()
{
	return  Boundary_id;
}

int Element::getElementType()
{
	return element_type;
}

void Element::setElementType(int Element_type)
{
	element_type = Element_type;
}

void Element::allocateNodes(std::vector<Node*>* list_of_nodes)
{
	pNode = list_of_nodes;
	//cout << "pnode:" << pNode << endl;
}
