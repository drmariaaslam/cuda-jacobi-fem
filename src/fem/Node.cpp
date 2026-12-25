#include "Node.h"

Node::Node(void)
{
	this->nodeId = 0;
	this->x = 0.0;
	this->y = 0.0;
	this->z = 0.0;
}

Node::Node(int id, double _x, double _y, double _z)
{
	this->nodeId = id;
	this->x = _x;
	this->y = _y;
	this->z = _z;
}

Node::~Node() {}

void Node::set_NodeID(int id)
{
	this->nodeId = id;
}

int  Node::get_NodeID()
{
	return nodeId;
}

void Node::set_x(double _x)
{
	this->x = _x;
}

double Node::get_x()
{
	return x;
}

void Node::set_y(double _y)
{
	this->y = _y;
}

double Node::get_y()
{
	return y;
}

void Node::set_z(double _z)
{
	this->z = _z;
}
double Node::get_z()
{
	return z;
}
