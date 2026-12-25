#pragma once
#include <iostream>
#include <vector>
#include <iterator>
using namespace std;

class Node
{
private:
	int nodeId;
	double x, y, z;

public:
	Node(void);
	Node(int id, double _x, double _y, double _z);
	~Node(void);
	void set_NodeID(int);
	int get_NodeID();
	void set_x(double);
	double get_x();
	void set_y(double);
	double get_y();
	void set_z(double);
	double get_z();
};
