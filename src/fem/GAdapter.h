#pragma once
#include<iostream>
#include<fstream>
#include<vector>
using namespace std;
enum EleType{
	POINT=0,
	EDGE = 1,
	TRIANGLE=2
};
class GAdapter
{
protected:
	ifstream f_node;
	ifstream f_elem;
public:
	GAdapter();
	~GAdapter();
	
};
